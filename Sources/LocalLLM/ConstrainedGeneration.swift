#if os(macOS)
import Foundation
import MLX
import MLXLMCommon

/// Masks every token that would take the output outside the schema; an
/// end-of-turn token only once the JSON is complete. The sampled token is
/// read back each step (constraining needs it before the next mask).
struct JSONConstraint: LogitProcessor {
    let index: JSONTokenIndex
    var grammar: JSONGrammar

    mutating func prompt(_ prompt: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray {
        let vocab = logits.dim(-1)
        var (free, extra) = index.next(grammar)
        if !free, extra.isEmpty { extra = Array(index.eos) }  // never an all -inf row
        // Built on the GPU: a precomputed base, and the few extra ids scattered in.
        var mask = free ? MLXArray(index.stringSafeMask(width: vocab)) : MLX.full([vocab], values: MLXArray(-Float.infinity), dtype: .float32)
        let ids = extra.filter { $0 < vocab }.map(Int32.init)
        if !ids.isEmpty { mask[MLXArray(ids)] = MLXArray(Float(0)) }
        return logits + mask.reshaped(1, vocab).asType(logits.dtype)
    }

    mutating func didSample(token: MLXArray) {
        let id = token.item(Int.self)
        guard !index.eos.contains(id) else { return }
        for c in index.scalars(of: id) where !grammar.feed(c) { break }
    }
}

/// A constrained generation's text and timing.
public struct JSONGeneration: Sendable {
    public var text: String
    /// The output reached the end of the schema (false: the token limit cut it).
    public var complete: Bool
    public var promptTokens: Int
    public var generationTokens: Int
    public var promptSeconds: TimeInterval
    public var generationSeconds: TimeInterval
}

/// Token indexes by model, built on first use (decoding the whole
/// vocabulary takes a moment).
final class JSONTokenIndexCache: @unchecked Sendable {
    static let shared = JSONTokenIndexCache()
    private let lock = NSLock()
    private var indexes: [String: JSONTokenIndex] = [:]

    func index(for modelID: String, build: () -> JSONTokenIndex) -> JSONTokenIndex {
        lock.lock()
        defer { lock.unlock() }
        if let found = indexes[modelID] { return found }
        let made = build()
        indexes[modelID] = made
        return made
    }
}

extension LocalLLM {
    /// Generates a reply that is a JSON document of `schema`'s shape: at
    /// each step only tokens that keep it valid can be sampled. One fresh
    /// generation (no session, no tools, no thinking).
    public func generateJSON(_ messages: [ChatMessage], schema: JSONSchema, maxTokens: Int? = nil) async throws -> JSONGeneration {
        let container = try await requireContainer()
        let parameters = generateParameters()
        let modelID = configuration.modelID
        let limit = maxTokens ?? configuration.maxTokens
        return try await container.perform { context in
            let eos = context.configuration.eosTokenIds
                .union(context.configuration.extraEOSTokens.compactMap { context.tokenizer.convertTokenToId($0) })
                .union([context.tokenizer.eosTokenId].compactMap { $0 })
            let index = JSONTokenIndexCache.shared.index(for: modelID) { Self.tokenIndex(context.tokenizer, eos: eos) }

            let chat = messages.map { m -> Chat.Message in
                let role: Chat.Message.Role = switch m.role {
                case .system: .system
                case .user: .user
                case .assistant: .assistant
                case .tool: .tool
                }
                return Chat.Message(role: role, content: m.content)
            }
            let input = try await context.processor.prepare(input: UserInput(chat: chat, additionalContext: ["enable_thinking": false]))
            // Tokens only, flattened (a vision-language processor returns [1, N]).
            let tokens = input.text.tokens.flattened()
            let start = Date.timeIntervalSinceReferenceDate
            var promptSeconds: TimeInterval = 0
            var ids: [Int] = []
            var complete = false
            try withError { mlxError in
                var iterator = try TokenIterator(
                    input: LMInput(text: LMInput.Text(tokens: tokens)), model: context.model,
                    cache: context.model.newCache(parameters: parameters),
                    processor: JSONConstraint(index: index, grammar: JSONGrammar(schema)),
                    sampler: parameters.sampler(), maxTokens: limit)
                promptSeconds = Date.timeIntervalSinceReferenceDate - start
                var grammar = JSONGrammar(schema)
                while let token = iterator.next() {
                    if Task.isCancelled { break }
                    if eos.contains(token) || token == context.tokenizer.unknownTokenId { complete = grammar.canEnd; break }
                    ids.append(token)
                    for c in index.scalars(of: token) where !grammar.feed(c) { break }
                    if grammar.done { complete = true }
                }
                try mlxError.check()
            }
            let text = context.tokenizer.decode(tokenIds: ids, skipSpecialTokens: true)
            return JSONGeneration(text: text, complete: complete, promptTokens: tokens.dim(-1), generationTokens: ids.count,
                                  promptSeconds: promptSeconds,
                                  generationSeconds: Date.timeIntervalSinceReferenceDate - start - promptSeconds)
        }
    }

    /// Every token's text, special ones marked (chat markers, thinking tags).
    static func tokenIndex(_ tokenizer: any Tokenizer, eos: Set<Int>) -> JSONTokenIndex {
        var tokens: [(id: Int, text: String, special: Bool)] = []
        var misses = 0
        var id = 0
        while misses < 5_000 {
            defer { id += 1 }
            guard tokenizer.convertIdToToken(id) != nil else { misses += 1; continue }
            misses = 0
            let text = tokenizer.decode(tokenIds: [id], skipSpecialTokens: false)
            let plain = tokenizer.decode(tokenIds: [id], skipSpecialTokens: true)
            tokens.append((id, text, plain.isEmpty && !text.isEmpty))
        }
        return JSONTokenIndex(tokens: tokens, eos: eos)
    }
}
#endif
