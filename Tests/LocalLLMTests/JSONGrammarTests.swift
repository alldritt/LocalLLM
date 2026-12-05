import Foundation
import Testing
@testable import LocalLLM

@Suite("JSON grammar and token index")
struct JSONGrammarTests {
    static let record = JSONSchema.object([
        .init("date", .anyString), .init("start", .nullable(.anyString)),
        .init("relevant", .string(oneOf: ["yes", "no", "unclear"])), .init("amount", .number),
    ], required: ["date", "relevant"])
    static let reply = JSONSchema.object([.init("about", .anyString), .init("records", .array(record))])

    func accepts(_ schema: JSONSchema, _ text: String) -> Bool {
        var g = JSONGrammar(schema)
        return g.feed(text) && g.canEnd
    }

    @Test("documents of the schema's shape, and nothing else")
    func shapes() {
        #expect(accepts(Self.reply, #"{"about": "receipts", "records": [{"date": "2026-07-01", "relevant": "yes", "amount": -22.10}]}"#))
        #expect(accepts(Self.reply, #"{"records": [], "about": "a gala"}"#))  // any order
        #expect(accepts(Self.reply, "{\n  \"about\": \"x \\\"quoted\\\" \\u00e9\",\n  \"records\": [ ]\n}"))
        #expect(!accepts(Self.reply, #"{"about": "x"}"#))  // a required key missing
        #expect(!accepts(Self.reply, #"{"about": "x", "records": [], "extra": 1}"#))  // an unknown key
        #expect(!accepts(Self.reply, #"{"about": "x", "about": "y", "records": []}"#))  // a key twice
        #expect(!accepts(Self.reply, #"{"about": "x", "records": [{"date": "d", "relevant": "maybe"}]}"#))  // not one of the values
        #expect(!accepts(Self.reply, #"{"about": "x", "records": [{"date": "d", "relevant": "yes", "amount": "12"}]}"#))  // a string for a number
        #expect(accepts(Self.reply, #"{"about": "x", "records": [{"date": "d", "start": null, "relevant": "no"}]}"#))
        #expect(!accepts(Self.reply, #"{"about": "x", "records": []} trailing"#))
        #expect(!accepts(.integer, "1.5") && accepts(.integer, "-15") && !accepts(.number, "01") && accepts(.number, "1e-3"))
        #expect(accepts(.map(.anyString), #"{"start": "18:00", "location": ""}"#) && !accepts(.map(.anyString), #"{"a": 1}"#))
        #expect(accepts(.any, #"{"a": [1, true, null, {"b": "c"}]}"#))
        var g = JSONGrammar(.anyString)
        let raw = g.feed("\"line\nbreak")
        #expect(!raw)  // a raw control character
    }

    @Test("whitespace is bounded, so a model can't loop on newlines")
    func whitespace() {
        var g = JSONGrammar(Self.reply)
        let run = g.feed("{" + String(repeating: " ", count: JSONGrammar.maxWhitespaceRun))
        let more = g.feed(" ")
        #expect(run && !more)
    }

    @Test("prefixes: what may come next mid-document")
    func prefixes() {
        var g = JSONGrammar(Self.reply)
        let rec = g.feed(#"{"rec"#)
        #expect(rec && !g.canEnd)
        var key = g
        let recx = key.feed("x")
        #expect(!recx)  // no key starts "recx"
        let date = g.feed(#"ords": [{"date": "2026"#)
        #expect(date && g.inFreeString)
        var e = g
        let un = e.feed(#"", "relevant": "un"#)
        let unx = e.feed("x")
        #expect(un && !unx)
    }

    // A toy vocabulary: what the index lets through at each state.
    static let vocab: [(id: Int, text: String, special: Bool)] = [
        (0, "{", false), (1, "\"", false), (2, "about", false), (3, "\":", false), (4, " \"", false), (5, "hello", false),
        (6, "\",", false), (7, "\"}", false), (8, "}", false), (9, " world", false), (10, "<|im_end|>", true),
        (11, "records", false), (12, "\": [", false), (13, "]}", false), (14, "re", false), (15, "x", false), (16, "\\n", false),
    ]

    @Test("the index allows exactly the tokens that keep the document valid")
    func index() {
        let index = JSONTokenIndex(tokens: Self.vocab, eos: [10])
        let schema = JSONSchema.object([.init("about", .anyString), .init("records", .array(.anyString))])
        var g = JSONGrammar(schema)
        #expect(Set(index.allowed(g)) == [0])  // only "{"
        _ = g.feed("{")
        #expect(Set(index.allowed(g)) == [1, 4])  // a key's quote, after a space or not (both keys required: no "}")
        _ = g.feed("\"")
        #expect(Set(index.allowed(g)) == [2, 11, 14])  // "about", "records", "re"
        _ = g.feed("about\": \"")
        // Inside a free string: every safe token, plus the quote-holding ones that close it validly.
        #expect(Set(index.allowed(g)) == [0, 2, 5, 8, 9, 11, 13, 14, 15, 1, 4, 6, 16])  // not "\":", "\"}" (records still needed)
        _ = g.feed("hello\", \"records\": [\"x\"]")
        #expect(Set(index.allowed(g)) == [8])  // "}" only
        _ = g.feed("}")
        #expect(Set(index.allowed(g)) == [10])  // then end-of-turn, nothing else
        #expect(!index.allowed(JSONGrammar(.anyString)).contains(10))  // never before the end
    }
}
