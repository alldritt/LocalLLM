import Foundation

/// A model's vocabulary arranged for constrained decoding: which tokens may
/// come next for a `JSONGrammar` state. Built once per model.
///
/// Tokens are sorted by their text, so tokens that share a prefix sit
/// together: a walk feeds each token's scalars to a copy of the grammar,
/// reusing the states of the shared prefix, and skips every token that
/// starts with a prefix already rejected. Inside a free string almost every
/// token is fine, so those are precomputed and only tokens holding a quote,
/// a backslash or a control character are walked.
public final class JSONTokenIndex: @unchecked Sendable {
    /// Each id's text as scalars (empty for ids with no usable text).
    let byID: [[UInt32]]
    /// Every usable token, sorted by text; and its longest common prefix
    /// with the one before it.
    let sorted: [Int]
    let lcp: [Int]
    /// Tokens fine anywhere inside a free string.
    let stringSafe: [Int]
    /// The rest (quote, backslash, control character), sorted, with lcp.
    let unsafeSorted: [Int]
    let unsafeLcp: [Int]
    /// For each position, the end of the run sharing its first two scalars:
    /// a rejected second character skips the whole run at once.
    let end2: [Int]
    let unsafeEnd2: [Int]
    /// End-of-turn tokens: allowed only once the document is complete.
    public let eos: Set<Int>
    /// Runs of `sorted` / `unsafeSorted` sharing a first scalar, so each
    /// first character is tried once.
    let groups: [Group]
    let unsafeGroups: [Group]
    struct Group { var first: UInt32; var range: Range<Int> }

    private let lock = NSLock()
    private var safeMasks: [Int: [Float]] = [:]

    /// - Parameters:
    ///   - tokens: every id with its decoded text; special tokens (chat
    ///     markers, thinking tags) are never allowed inside the document.
    ///   - eos: the ids that end a turn.
    public init(tokens: [(id: Int, text: String, special: Bool)], eos: Set<Int>) {
        let size = (tokens.map(\.id).max() ?? -1) + 1
        var byID = [[UInt32]](repeating: [], count: size)
        var usable: [Int] = []
        var safe: [Int] = []
        var unsafe: [Int] = []
        for t in tokens where !t.special && !t.text.isEmpty && !eos.contains(t.id) {
            let scalars = t.text.unicodeScalars.map(\.value)
            byID[t.id] = scalars
            usable.append(t.id)
            if scalars.contains(where: { $0 == 0x22 || $0 == 0x5C || $0 < 0x20 }) { unsafe.append(t.id) } else { safe.append(t.id) }
        }
        func order(_ ids: [Int]) -> ([Int], [Int]) {
            let s = ids.sorted { byID[$0].lexicographicallyPrecedes(byID[$1]) }
            var l = [Int](repeating: 0, count: s.count)
            for i in s.indices.dropFirst() {
                let a = byID[s[i - 1]], b = byID[s[i]]
                var k = 0
                while k < a.count, k < b.count, a[k] == b[k] { k += 1 }
                l[i] = k
            }
            return (s, l)
        }
        self.byID = byID
        (sorted, lcp) = order(usable)
        stringSafe = safe
        (unsafeSorted, unsafeLcp) = order(unsafe)
        self.eos = eos
        func runs(_ ids: [Int]) -> [Group] {
            var out: [Group] = []
            for (i, id) in ids.enumerated() {
                let first = byID[id][0]
                if let last = out.last, last.first == first { out[out.count - 1].range = last.range.lowerBound ..< i + 1 } else { out.append(Group(first: first, range: i ..< i + 1)) }
            }
            return out
        }
        groups = runs(sorted)
        unsafeGroups = runs(unsafeSorted)
        func ends(_ lcp: [Int]) -> [Int] {
            var e = [Int](repeating: 0, count: lcp.count)
            for i in lcp.indices.reversed() { e[i] = i + 1 < lcp.count && lcp[i + 1] >= 2 ? e[i + 1] : i + 1 }
            return e
        }
        end2 = ends(lcp)
        unsafeEnd2 = ends(unsafeLcp)
    }

    /// 0 for every token fine inside a free string, -inf for the rest; one
    /// per logits width (a model's may be wider than its vocabulary).
    public func stringSafeMask(width: Int) -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        if let m = safeMasks[width] { return m }
        var m = [Float](repeating: -.infinity, count: width)
        for id in stringSafe where id < width { m[id] = 0 }
        safeMasks[width] = m
        return m
    }

    /// What may come next: inside a free string, every string-safe token
    /// plus `extra`; elsewhere just `extra`.
    public func next(_ g: JSONGrammar) -> (freeString: Bool, extra: [Int]) {
        if g.done { return (false, Array(eos)) }
        var out: [Int] = g.canEnd ? Array(eos) : []
        if g.inFreeString {
            walk(g, unsafeSorted, unsafeLcp, unsafeEnd2, unsafeGroups, asciiOnly: false, into: &out)
            return (true, out)
        }
        walk(g, sorted, lcp, end2, groups, asciiOnly: !g.inString, into: &out)
        return (false, out)
    }

    public func scalars(of id: Int) -> [UInt32] { id < byID.count ? byID[id] : [] }

    /// The ids that may come next (all of them, for tests).
    public func allowed(_ g: JSONGrammar) -> [Int] {
        let (free, extra) = next(g)
        return free ? stringSafe + extra : extra
    }

    private func walk(_ g: JSONGrammar, _ ids: [Int], _ lcp: [Int], _ end2: [Int], _ groups: [Group], asciiOnly: Bool,
                      into out: inout [Int]) {
        for group in groups {
            if asciiOnly, group.first >= 0x80 { continue }
            var first = g
            guard first.feed(group.first) else { continue }
            var states = [g, first]  // states[k]: the grammar after a token's first k scalars
            var failed = Int.max  // length of the last rejected prefix
            var i = group.range.lowerBound
            while i < group.range.upperBound {
                let shared = i == group.range.lowerBound ? 1 : max(lcp[i], 1)
                if shared >= failed { i += 1; continue }  // starts with a rejected prefix
                failed = Int.max
                let s = byID[ids[i]]
                if states.count > shared + 1 { states.removeSubrange((shared + 1)...) }
                var ok = true
                for k in shared ..< s.count {
                    var next = states[k]
                    guard next.feed(s[k]) else { failed = k + 1; ok = false; break }
                    states.append(next)
                }
                if ok { out.append(ids[i]) }
                // A rejected second scalar rejects its whole run.
                i = !ok && failed == 2 ? max(end2[i], i + 1) : i + 1
            }
        }
    }
}
