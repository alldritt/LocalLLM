import Foundation

/// The shape a constrained generation must produce: a small JSON-schema
/// subset that covers what an assistant's structured calls need.
public indirect enum JSONSchema: Sendable, Hashable {
    /// An object with known properties (no others). Any order; the
    /// required ones must all appear before it closes.
    case object([Property], required: Set<String>)
    /// An object with any string keys, every value of one shape.
    case map(JSONSchema)
    case array(JSONSchema)
    /// A string; with `oneOf`, exactly one of those values.
    case string(oneOf: [String]? = nil)
    case number
    case integer
    case boolean
    case null
    /// The shape, or `null`.
    case nullable(JSONSchema)
    /// Any JSON value.
    case any

    public struct Property: Sendable, Hashable {
        public var name: String
        public var schema: JSONSchema
        public init(_ name: String, _ schema: JSONSchema) {
            self.name = name
            self.schema = schema
        }
    }

    /// An object whose listed properties are all required.
    public static func object(_ properties: [Property]) -> JSONSchema {
        .object(properties, required: Set(properties.map(\.name)))
    }

    public static let anyString = JSONSchema.string(oneOf: nil)
}

/// An incremental JSON parser over Unicode scalars that accepts exactly the
/// documents a `JSONSchema` allows (with bounded whitespace), one scalar at
/// a time. `feed` says whether a scalar may come next; a copy is cheap, so
/// a caller can try a token's scalars on a copy.
public struct JSONGrammar: Sendable {
    /// Whitespace allowed in a row between structural characters; without a
    /// bound a model can loop on newlines forever.
    public static let maxWhitespaceRun = 16
    /// Longest string value or key, in scalars.
    public static let maxStringLength = 4000
    /// Digits in a number.
    public static let maxDigits = 18

    enum Frame: Sendable {
        case value(JSONSchema)
        case object(Obj)
        case array(Arr)
        case string(Str)
        case number(Num)
        case literal([UInt32], Int)
    }

    struct Obj: Sendable {
        enum Phase: Sendable, Equatable { case open, needKey, inKey, colon(String), afterValue }
        var properties: [String: JSONSchema]
        var order: [String]
        var mapValue: JSONSchema?
        var required: Set<String>
        var seen: Set<String> = []
        var phase: Phase = .open
        var key = Str(options: nil, keepBuffer: true, allowEscapes: false)

        var remaining: [String] { order.filter { !seen.contains($0) } }
        var canClose: Bool { required.isSubset(of: seen) }
        var canContinue: Bool { mapValue != nil || !remaining.isEmpty }
    }

    struct Arr: Sendable {
        enum Phase: Sendable { case open, needItem, afterItem }
        var item: JSONSchema
        var phase: Phase = .open
    }

    struct Str: Sendable {
        enum Step { case accept, reject, close }
        /// Remaining allowed values (scalars), or nil for any string.
        var options: [[UInt32]]?
        var keepBuffer: Bool
        var allowEscapes: Bool
        var buffer: [UInt32] = []
        var count = 0
        /// 0: none; 1: after a backslash; 2…5: hex digits of \u still to come.
        var escape = 0

        init(options: [String]?, keepBuffer: Bool, allowEscapes: Bool) {
            self.options = options.map { $0.map { Array($0.unicodeScalars.map(\.value)) } }
            self.keepBuffer = keepBuffer || options != nil
            self.allowEscapes = allowEscapes && options == nil
        }

        var isFree: Bool { options == nil && escape == 0 && !keepBuffer }

        mutating func feed(_ c: UInt32) -> Step {
            if escape == 1 {
                // \" \\ \/ \b \f \n \r \t, or \u and four hex digits.
                if c == 0x75 { escape = 5; return .accept }
                guard [0x22, 0x5C, 0x2F, 0x62, 0x66, 0x6E, 0x72, 0x74].contains(c) else { return .reject }
                escape = 0
                count += 1
                return .accept
            }
            if escape > 1 {
                guard JSONGrammar.isHex(c) else { return .reject }
                escape = escape == 2 ? 0 : escape - 1
                if escape == 0 { count += 1 }
                return .accept
            }
            if c == 0x22 {  // closing quote
                if let options { return options.contains(buffer) ? .close : .reject }
                return .close
            }
            if c == 0x5C {
                guard allowEscapes else { return .reject }
                escape = 1
                return .accept
            }
            guard c >= 0x20, count < JSONGrammar.maxStringLength else { return .reject }
            if let options {
                let next = buffer + [c]
                let still = options.filter { $0.count >= next.count && Array($0.prefix(next.count)) == next }
                guard !still.isEmpty else { return .reject }
                self.options = still
            }
            if keepBuffer { buffer.append(c) }
            count += 1
            return .accept
        }
    }

    struct Num: Sendable {
        enum Step { case accept, reject, end }
        enum Phase: Sendable { case sign, zero, int, dot, frac, e, eSign, exp }
        var integer: Bool
        var phase: Phase = .sign
        var digits = 0

        var complete: Bool { [.zero, .int, .frac, .exp].contains(phase) }

        mutating func feed(_ c: UInt32) -> Step {
            let digit = c >= 0x30 && c <= 0x39
            if digit {
                digits += 1
                guard digits <= JSONGrammar.maxDigits else { return .reject }
            }
            switch phase {
            case .sign:
                if c == 0x30 { phase = .zero; return .accept }
                if digit { phase = .int; return .accept }
                return .reject
            case .zero, .int:
                if digit { if phase == .zero { return .reject }; return .accept }
                if c == 0x2E, !integer { phase = .dot; return .accept }
                if c == 0x65 || c == 0x45, !integer { phase = .e; return .accept }
                return .end
            case .dot:
                if digit { phase = .frac; return .accept }
                return .reject
            case .frac:
                if digit { return .accept }
                if c == 0x65 || c == 0x45 { phase = .e; return .accept }
                return .end
            case .e:
                if c == 0x2B || c == 0x2D { phase = .eSign; return .accept }
                if digit { phase = .exp; return .accept }
                return .reject
            case .eSign:
                if digit { phase = .exp; return .accept }
                return .reject
            case .exp:
                if digit { return .accept }
                return .end
            }
        }
    }

    var stack: [Frame]
    var whitespace = 0
    /// The root value is complete.
    public private(set) var done = false

    public init(_ schema: JSONSchema) {
        stack = [.value(schema)]
    }

    /// The document may end here: complete, or a root number that could stop.
    public var canEnd: Bool {
        if done { return true }
        if stack.count == 1, case .number(let n) = stack[0] { return n.complete }
        return false
    }

    /// Inside a string value with no constraint on its characters: every
    /// character but a quote, a backslash or a control character is fine.
    public var inFreeString: Bool {
        guard case .string(let s) = stack.last else { return false }
        return s.isFree && s.count < Self.maxStringLength - 256
    }

    /// Inside a string or a key, where any character may be valid; outside
    /// one, only ASCII (JSON's structure) can come next.
    public var inString: Bool {
        switch stack.last {
        case .string: true
        case .object(let o): o.phase == .inKey
        default: false
        }
    }

    public mutating func feed(_ text: String) -> Bool {
        for s in text.unicodeScalars where !feed(s.value) { return false }
        return true
    }

    public mutating func feed(_ c: UInt32) -> Bool {
        guard !done else { return false }
        let ws = c == 0x20 || c == 0x0A || c == 0x0D || c == 0x09
        while let top = stack.last {
            switch top {
            case .value(let schema):
                if ws { return takeWhitespace() }
                guard let frame = Self.start(schema, c) else { return false }
                whitespace = 0
                stack[stack.count - 1] = frame
                return true

            case .string(var s):
                switch s.feed(c) {
                case .accept: stack[stack.count - 1] = .string(s); return true
                case .reject: return false
                case .close: pop(); return true
                }

            case .number(var n):
                switch n.feed(c) {
                case .accept: stack[stack.count - 1] = .number(n); return true
                case .reject: return false
                case .end: pop(); if done { return false }; continue  // the character belongs to the parent
                }

            case .literal(let target, let i):
                guard target[i] == c else { return false }
                if i + 1 == target.count { pop() } else { stack[stack.count - 1] = .literal(target, i + 1) }
                return true

            case .object(var o):
                if o.phase != .inKey, ws { return takeWhitespace() }
                switch o.phase {
                case .open, .needKey:
                    if c == 0x22 {
                        guard o.canContinue else { return false }
                        o.key = Str(options: o.mapValue == nil ? o.remaining : nil, keepBuffer: true, allowEscapes: false)
                        o.phase = .inKey
                        stack[stack.count - 1] = .object(o)
                        whitespace = 0
                        return true
                    }
                    if c == 0x7D, o.phase == .open, o.canClose { pop(); return true }
                    return false
                case .inKey:
                    switch o.key.feed(c) {
                    case .accept: stack[stack.count - 1] = .object(o); return true
                    case .reject: return false
                    case .close:
                        let name = String(String.UnicodeScalarView(o.key.buffer.compactMap(Unicode.Scalar.init)))
                        guard o.mapValue != nil || !o.seen.contains(name) else { return false }
                        o.phase = .colon(name)
                        stack[stack.count - 1] = .object(o)
                        return true
                    }
                case .colon(let name):
                    guard c == 0x3A else { return false }
                    o.seen.insert(name)
                    o.phase = .afterValue
                    stack[stack.count - 1] = .object(o)
                    stack.append(.value(o.mapValue ?? o.properties[name] ?? .any))
                    whitespace = 0
                    return true
                case .afterValue:
                    if c == 0x2C, o.canContinue {
                        o.phase = .needKey
                        stack[stack.count - 1] = .object(o)
                        whitespace = 0
                        return true
                    }
                    if c == 0x7D, o.canClose { pop(); return true }
                    return false
                }

            case .array(var a):
                if ws { return takeWhitespace() }
                switch a.phase {
                case .open, .needItem:
                    if c == 0x5D, a.phase == .open { pop(); return true }
                    a.phase = .afterItem
                    stack[stack.count - 1] = .array(a)
                    stack.append(.value(a.item))
                    continue  // the item's first character
                case .afterItem:
                    if c == 0x2C { a.phase = .needItem; stack[stack.count - 1] = .array(a); whitespace = 0; return true }
                    if c == 0x5D { pop(); return true }
                    return false
                }
            }
        }
        return false
    }

    private mutating func takeWhitespace() -> Bool {
        whitespace += 1
        return whitespace <= Self.maxWhitespaceRun
    }

    private mutating func pop() {
        stack.removeLast()
        whitespace = 0
        if stack.isEmpty { done = true }
    }

    /// The frame a value of this shape starts with this character.
    static func start(_ schema: JSONSchema, _ c: UInt32) -> Frame? {
        switch schema {
        case .object(let props, let required):
            guard c == 0x7B else { return nil }
            return .object(Obj(properties: Dictionary(props.map { ($0.name, $0.schema) }, uniquingKeysWith: { a, _ in a }),
                               order: props.map(\.name), mapValue: nil, required: required))
        case .map(let value):
            guard c == 0x7B else { return nil }
            return .object(Obj(properties: [:], order: [], mapValue: value, required: []))
        case .array(let item):
            guard c == 0x5B else { return nil }
            return .array(Arr(item: item))
        case .string(let options):
            guard c == 0x22 else { return nil }
            return .string(Str(options: options, keepBuffer: false, allowEscapes: true))
        case .number, .integer:
            var n = Num(integer: schema == .integer)
            if c == 0x2D { return .number(n) }  // the sign
            guard n.feed(c) == .accept else { return nil }
            return .number(n)
        case .boolean:
            if c == 0x74 { return .literal(Array("true".unicodeScalars.map(\.value)), 1) }
            if c == 0x66 { return .literal(Array("false".unicodeScalars.map(\.value)), 1) }
            return nil
        case .null:
            return c == 0x6E ? .literal(Array("null".unicodeScalars.map(\.value)), 1) : nil
        case .nullable(let inner):
            return c == 0x6E ? .literal(Array("null".unicodeScalars.map(\.value)), 1) : start(inner, c)
        case .any:
            switch c {
            case 0x7B: return start(.map(.any), c)
            case 0x5B: return start(.array(.any), c)
            case 0x22: return start(.anyString, c)
            case 0x74, 0x66: return start(.boolean, c)
            case 0x6E: return start(.null, c)
            default: return start(.number, c)
            }
        }
    }

    static func isHex(_ c: UInt32) -> Bool {
        (c >= 0x30 && c <= 0x39) || (c >= 0x41 && c <= 0x46) || (c >= 0x61 && c <= 0x66)
    }
}
