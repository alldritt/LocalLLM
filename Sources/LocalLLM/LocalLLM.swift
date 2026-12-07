#if os(macOS)
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

public struct ModelPreset: Sendable, Identifiable, Hashable {
    public let id: String              // HuggingFace repo ID
    public let displayName: String
    public let parameterLabel: String  // "32B", "14B", etc.
    public let expectedDownloadBytes: Int64

    public init(id: String, displayName: String, parameterLabel: String, expectedDownloadBytes: Int64) {
        self.id = id
        self.displayName = displayName
        self.parameterLabel = parameterLabel
        self.expectedDownloadBytes = expectedDownloadBytes
    }


    /// MoE: 30B total weights resident, only ~3B active per token — runs much
    /// faster than the dense 32B at a similar memory footprint.
    public static let qwen3_30B_A3B_4bit = ModelPreset(
        id: "mlx-community/Qwen3-30B-A3B-4bit",
        displayName: "Qwen 3 30B A3B MoE (4-bit)",
        parameterLabel: "30B-A3B",
        expectedDownloadBytes: 17_200_000_000
    )


    public static let qwen3_5_35B_A3B_4bit = ModelPreset(
        id: "mlx-community/Qwen3.5-35B-A3B-4bit",
        displayName: "Qwen 3.5 35B A3B MoE (4-bit)",
        parameterLabel: "35B",
        expectedDownloadBytes: 19_800_000_000
    )

    /// Qwen 3.6 (April 2026): 3.5's architecture (qwen3_5_moe), retrained
    /// with more weight on tool calls and agent work.
    public static let qwen3_6_35B_A3B_4bit = ModelPreset(
        id: "mlx-community/Qwen3.6-35B-A3B-4bit",
        displayName: "Qwen 3.6 35B A3B MoE (4-bit)",
        parameterLabel: "35B",
        expectedDownloadBytes: 20_430_000_000
    )

    /// Dense 31B: much slower than the MoE models (~11 tok/s on an M1 Max),
    /// but more accurate on factual recall, and says when it isn't sure.
    /// Needs a stop on its own end-of-turn token (<turn|>), not just <eos>.
    public static let gemma4_31B_4bit = ModelPreset(
        id: "mlx-community/gemma-4-31b-it-4bit",
        displayName: "Gemma 4 31B (4-bit)",
        parameterLabel: "31B",
        expectedDownloadBytes: 18_440_000_000
    )

    /// MoE: 80B total, ~3B active per token. Fast (~38 tok/s on an M1 Max)
    /// with broad recall, but ~43 GB resident: 64 GB Macs only.
    public static let qwen3_next_80B_A3B_4bit = ModelPreset(
        id: "mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit",
        displayName: "Qwen 3 Next 80B A3B MoE (4-bit)",
        parameterLabel: "80B-A3B",
        expectedDownloadBytes: 44_860_000_000
    )

    public static let qwen3_5_27B_4bit = ModelPreset(
        id: "mlx-community/Qwen3.5-27B-4bit",
        displayName: "Qwen 3.5 27B (4-bit)",
        parameterLabel: "27B",
        expectedDownloadBytes: 15_500_000_000
    )

    public static let qwen3_5_9B_4bit = ModelPreset(
        id: "mlx-community/Qwen3.5-9B-MLX-4bit",
        displayName: "Qwen 3.5 9B (4-bit)",
        parameterLabel: "9B",
        expectedDownloadBytes: 5_200_000_000
    )

    public static let qwen3_8B_4bit = ModelPreset(
        id: "mlx-community/Qwen3-8B-4bit",
        displayName: "Qwen 3 8B (4-bit)",
        parameterLabel: "8B",
        expectedDownloadBytes: 4_610_000_000
    )



    public static let qwen2_5_14B_4bit = ModelPreset(
        id: "mlx-community/Qwen2.5-14B-Instruct-4bit",
        displayName: "Qwen 2.5 14B (legacy baseline)",
        parameterLabel: "14B",
        expectedDownloadBytes: 8_500_000_000
    )




    public static let all: [ModelPreset] = [
        .qwen3_next_80B_A3B_4bit,
        .gemma4_31B_4bit,
        .qwen3_6_35B_A3B_4bit,
        .qwen3_5_35B_A3B_4bit,
        .qwen3_5_27B_4bit,
        .qwen3_5_9B_4bit,
        .qwen3_30B_A3B_4bit,
        .qwen3_8B_4bit,
        .qwen2_5_14B_4bit,
    ]
}

public struct LocalLLMGenerationStats: Sendable, Hashable {
    public let promptTokens: Int
    public let generationTokens: Int
    public let promptSeconds: Double
    public let generationSeconds: Double
    public let toolPasses: Int

    public var promptTokensPerSecond: Double {
        promptSeconds > 0 ? Double(promptTokens) / promptSeconds : 0
    }
    public var generationTokensPerSecond: Double {
        generationSeconds > 0 ? Double(generationTokens) / generationSeconds : 0
    }
    public var totalSeconds: Double { promptSeconds + generationSeconds }
}

public actor LocalLLM {
    public struct Configuration: Sendable {
        public var modelID: String
        public var maxTokens: Int
        public var temperature: Float
        public var topP: Float
        public var maxContextTokens: Int
        public var estimatedCharsPerToken: Double
        /// Lower temperature used during turns that have tools registered. Qwen and other
        /// tool-calling models emit more reliable JSON at lower sampling temperatures.
        public var toolTemperature: Float
        /// Rough total download size for the configured model. Used only to drive the progress bar
        /// because the HF Hub progress is file-count-weighted and crawls inside large shards.
        public var expectedDownloadBytes: Int64
        /// Forwarded to the chat template as the `enable_thinking` kwarg. Qwen3 reads this to
        /// emit (or suppress) its `<think>…</think>` reasoning block; templates that don't
        /// reference the kwarg (Qwen2.5, Llama) simply ignore it. Defaults to `false` because
        /// node/tool-calling flows want fast, direct answers without reasoning-token overhead.
        public var enableThinking: Bool

        public init(
            modelID: String = "mlx-community/Qwen3.5-9B-MLX-4bit",
            maxTokens: Int = 2048,
            temperature: Float = 0.7,
            topP: Float = 0.95,
            maxContextTokens: Int = 8192,
            estimatedCharsPerToken: Double = 3.5,
            expectedDownloadBytes: Int64 = 5_200_000_000,
            toolTemperature: Float = 0.2,
            enableThinking: Bool = false
        ) {
            self.modelID = modelID
            self.maxTokens = maxTokens
            self.temperature = temperature
            self.topP = topP
            self.maxContextTokens = maxContextTokens
            self.estimatedCharsPerToken = estimatedCharsPerToken
            self.expectedDownloadBytes = expectedDownloadBytes
            self.toolTemperature = toolTemperature
            self.enableThinking = enableThinking
        }
    }

    public enum LoadState: Sendable, Equatable {
        case idle
        case downloading(fraction: Double, bytes: Int64, expected: Int64)
        case preparing
        case ready
        case failed(String)
    }

    public private(set) var configuration: Configuration
    public private(set) var state: LoadState = .idle

    private var container: ModelContainer?
    private var pollTask: Task<Void, Never>?

    public init(configuration: Configuration = .init()) {
        self.configuration = configuration
        MLX.GPU.set(cacheLimit: 1024 * 1024 * 1024)
    }

    public func load(
        progress: (@Sendable (LoadState) -> Void)? = nil
    ) async throws -> ModelContainer {
        if let container { return container }

        let expected = configuration.expectedDownloadBytes
        state = .downloading(fraction: 0, bytes: 0, expected: expected)
        progress?(state)

        let cacheDir = modelCacheDirectory()
        startDiskPolling(directory: cacheDir, expected: expected, progress: progress)

        do {
            let modelConfig = ModelConfiguration(id: configuration.modelID)
            let progressHandler: @Sendable (Progress) -> Void = { p in
                let fraction = p.fractionCompleted
                Task { [weak self] in
                    await self?.bumpFraction(fraction)
                }
            }
            let loaded: ModelContainer
            do {
                loaded = try await LLMModelFactory.shared.loadContainer(
                    from: FlatCacheDownloader(),
                    using: TransformersTokenizerLoader(),
                    configuration: modelConfig,
                    progressHandler: progressHandler
                )
            } catch let original where Self.isArchitectureMismatch(original) {
                // Some checkpoints only load through the vision-language models, such as
                // Gemma 4 26B-A4B in mlx-swift-lm 3.31, whose text-only Gemma 4 lacks the
                // mixture-of-experts layers. They run text-only chat just the same. If that
                // fails too, report the original error.
                do {
                    loaded = try await VLMModelFactory.shared.loadContainer(
                        from: FlatCacheDownloader(),
                        using: TransformersTokenizerLoader(),
                        configuration: modelConfig,
                        progressHandler: progressHandler
                    )
                } catch {
                    throw original
                }
            }

            pollTask?.cancel()
            pollTask = nil

            state = .preparing
            progress?(state)

            self.container = loaded
            self.state = .ready
            progress?(state)
            return loaded
        } catch {
            pollTask?.cancel()
            pollTask = nil
            self.state = .failed(String(describing: error))
            progress?(state)
            throw error
        }
    }

    /// The text-only model factory doesn't know the architecture, or knows it without some
    /// of the checkpoint's layers: errors worth retrying with `VLMModelFactory`.
    private static func isArchitectureMismatch(_ error: Error) -> Bool {
        if error is UpdateError { return true }
        if case ModelFactoryError.unsupportedModelType = error { return true }
        return false
    }

    public func updateConfiguration(_ update: @Sendable (inout Configuration) -> Void) {
        update(&configuration)
    }

    /// Drops the in-memory model, freeing its (multi-GB) weights. The next
    /// `load()` reloads from the on-disk cache. Used to coordinate residency
    /// with LocalImageGen's generator so a large text model and a large diffusion
    /// model are never resident at the same time.
    public func unload() {
        container = nil
        state = .idle
    }

    /// Drops the currently-loaded model and loads the chosen preset. The progress
    /// callback receives the same LoadState transitions as the initial `load()`.
    public func switchModel(
        to preset: ModelPreset,
        progress: (@Sendable (LoadState) -> Void)? = nil
    ) async throws {
        guard preset.id != configuration.modelID || container == nil else { return }
        container = nil
        configuration.modelID = preset.id
        configuration.expectedDownloadBytes = preset.expectedDownloadBytes
        state = .idle
        _ = try await load(progress: progress)
    }

    public func currentPreset() -> ModelPreset? {
        ModelPreset.all.first { $0.id == configuration.modelID }
    }

    /// Builds the KV cache for the static prefix (system + tools) and persists it to disk.
    /// Cheap no-op if a cache file already exists for this (model, system, tools) combination.
    /// Safe to call repeatedly; intended to run in the background after `load()` and after
    /// `switchModel(...)`.
    public func prewarmPrefix(
        composedSystemPrompt: String,
        tools: [any LocalLLMTool]
    ) async {
        let fingerprint = PrefixCacheManager.fingerprint(
            modelID: configuration.modelID,
            composedSystemPrompt: composedSystemPrompt,
            tools: tools
        )
        await prewarm(fingerprint: fingerprint, tools: tools, variants: (
            (composedSystemPrompt, "Hello."),
            (composedSystemPrompt, "What is on my calendar tomorrow?")
        ))
    }

    /// Like `prewarmPrefix`, for a system prompt that starts with a fixed part and goes on
    /// with text that changes (a date, a document). Caches just `systemPromptPrefix`; a
    /// `ChatSession` whose `systemPromptCachePrefix` is the same string reuses it whatever
    /// follows. The rest of the system prompt should follow a blank line, as the cached part
    /// is measured against that.
    public func prewarmSystemPromptPrefix(
        _ systemPromptPrefix: String,
        tools: [any LocalLLMTool]
    ) async {
        let composed = ChatSession.composedSystemContent(base: systemPromptPrefix, hasTools: !tools.isEmpty)
        let fingerprint = PrefixCacheManager.fingerprint(
            modelID: configuration.modelID,
            composedSystemPrompt: ChatSession.prefixFingerprintTag + composed,
            tools: tools
        )
        await prewarm(fingerprint: fingerprint, tools: tools, variants: (
            (composed + "\n\nToday is Monday.", "Hello."),
            (composed + "\n\n(Nothing more.)", "Hello.")
        ))
    }

    private func prewarm(
        fingerprint: String,
        tools: [any LocalLLMTool],
        variants: ((system: String, user: String), (system: String, user: String))
    ) async {
        if await PrefixCacheManager.shared.exists(fingerprint: fingerprint) {
            prefixCacheLog.debug("prewarm skipped (already present) fingerprint=\(fingerprint.prefix(12), privacy: .public)…")
            return
        }
        guard let container else {
            prefixCacheLog.error("prewarm aborted (container nil)")
            return
        }
        prefixCacheLog.info("prewarm starting fingerprint=\(fingerprint.prefix(12), privacy: .public)…")

        do { try await container.perform { context in
            let toolSpecs = tools.isEmpty
                ? nil
                : tools.map { ToolSpecBuilder.toolSpec(for: $0) }
            // Some chat templates (Qwen 3.x) refuse a conversation with no
            // user message, so the system prompt alone can't be rendered.
            // Render two variants that differ just after the part to cache
            // and keep their common token prefix: exactly what every real
            // request starts with. A few tokens are left off the end so the
            // boundary, where a tokenizer may merge differently, is never
            // cached.
            func render(_ system: String, _ user: String) throws -> [Int] {
                // add_generation_prompt:false rides additionalContext; the
                // TokenizerBridge honors it (3.x protocol has no parameter).
                try context.tokenizer.applyChatTemplate(
                    messages: [["role": "system", "content": system], ["role": "user", "content": user]],
                    tools: toolSpecs,
                    additionalContext: ["add_generation_prompt": false]
                )
            }
            let promptTokens: [Int]
            do {
                let a = try render(variants.0.system, variants.0.user)
                let b = try render(variants.1.system, variants.1.user)
                let common = zip(a, b).prefix { $0 == $1 }.count
                promptTokens = Array(a.prefix(max(0, common - Self.prewarmBoundaryMargin)))
            } catch {
                prefixCacheLog.error("prewarm couldn't render the prompt: \(String(describing: error), privacy: .public)")
                return
            }
            guard !promptTokens.isEmpty else {
                prefixCacheLog.error("prewarm found no common prefix to cache")
                return
            }

            let lmInput = LMInput(tokens: MLXArray(promptTokens))
            let cache = context.model.newCache(parameters: nil)
            // Guard the MLX work: prefill + eval run in the C++ layer, where an
            // error would otherwise hit `fatalError` and abort the process. With
            // `withError` it becomes a throw that the enclosing `try?` discards —
            // prewarm is a best-effort cache warm, so silently skipping is fine.
            try withError { mlxError in
                // Constructing the iterator runs the chunked prefill into `cache`; we never
                // call next() so no tokens are generated — cache holds exactly the prefix.
                _ = try TokenIterator(
                    input: lmInput,
                    model: context.model,
                    cache: cache,
                    parameters: GenerateParameters()
                )
                // Drain all pending GPU work into materialized arrays BEFORE save. Without
                // this `save()` internally calls eval() which collides with the in-flight
                // asyncEval from the iterator's prepare step, crashing with
                //   "A command encoder is already encoding to this command buffer".
                let stateArrays = cache.flatMap { $0.state }
                eval(stateArrays)
                Stream().synchronize()
                try mlxError.check()
            }
            let destination = await PrefixCacheManager.shared.reserveURL(for: fingerprint)
            do {
                try savePrefixCacheBundle(
                    url: destination,
                    cache: cache,
                    promptTokenCount: promptTokens.count
                )
                prefixCacheLog.info("prewarm saved tokens=\(promptTokens.count) -> \(destination.lastPathComponent, privacy: .public)")
            } catch {
                prefixCacheLog.error("prewarm save FAILED: \(error.localizedDescription, privacy: .public)")
            }
        } } catch {
            prefixCacheLog.error("prewarm failed: \(String(describing: error), privacy: .public)")
        }
    }

    /// Tokens left off the end of a prewarmed prefix: the system message's
    /// end marker and the next message's start, where tokenization may
    /// depend on what follows.
    static let prewarmBoundaryMargin = 8

    func generateParameters(forTools: Bool = false) -> GenerateParameters {
        GenerateParameters(
            maxTokens: configuration.maxTokens,
            temperature: forTools ? configuration.toolTemperature : configuration.temperature,
            topP: configuration.topP
        )
    }

    func requireContainer() async throws -> ModelContainer {
        if let container { return container }
        return try await load()
    }

    /// The model's native context window, read from its on-disk `config.json`
    /// (`max_position_embeddings`, adjusted for any RoPE scaling and clamped to a
    /// sliding-window cap when one is active). Returns `nil` if the model isn't
    /// downloaded yet or the config can't be parsed — this never triggers a
    /// download. Lets hosts size their context budget to the model instead of
    /// guessing a fixed default.
    public nonisolated static func nativeContextWindow(forModelID id: String) -> Int? {
        guard let url = configJSONURL(forModelID: id),
              let data = try? Data(contentsOf: url) else { return nil }

        struct ConfigFields: Decodable {
            let maxPositionEmbeddings: Int?
            let slidingWindow: Int?
            let useSlidingWindow: Bool?
            enum CodingKeys: String, CodingKey {
                case maxPositionEmbeddings = "max_position_embeddings"
                case slidingWindow = "sliding_window"
                case useSlidingWindow = "use_sliding_window"
            }
        }
        struct ModelConfigJSON: Decodable {
            let top: ConfigFields
            let textConfig: ConfigFields?
            init(from decoder: Decoder) throws {
                top = try ConfigFields(from: decoder)
                let keyed = try decoder.container(keyedBy: Key.self)
                textConfig = try keyed.decodeIfPresent(ConfigFields.self, forKey: .textConfig)
            }
            enum Key: String, CodingKey { case textConfig = "text_config" }
        }

        // Multimodal checkpoints (Qwen 3.5 VLM layouts) nest the language
        // model's fields under `text_config`; prefer top-level when present.
        guard let decoded = try? JSONDecoder().decode(ModelConfigJSON.self, from: data) else {
            return nil
        }
        let cfg = decoded.top.maxPositionEmbeddings != nil
            ? decoded.top
            : (decoded.textConfig ?? decoded.top)
        guard let base = cfg.maxPositionEmbeddings, base > 0 else { return nil }

        // `max_position_embeddings` is authoritative on modern HF configs — it
        // already reflects the usable length even when RoPE scaling is present
        // (llama3/yarn store the *extended* length here; `rope_scaling.factor`
        // is an internal frequency parameter, NOT a multiplier of this value).
        // So use it directly; multiplying by factor would wildly overshoot
        // (e.g. Llama 3.2's 131072 × 32).
        //
        // A sliding window caps *effective* attention below max_position. Apply
        // it only when the model actually enables it: Qwen2.5 ships a window but
        // sets `use_sliding_window: false`; Qwen3 reports a null window; Mistral
        // omits the flag but ships a real, active window.
        if (cfg.useSlidingWindow ?? true), let sw = cfg.slidingWindow, sw > 0 {
            return min(base, sw)
        }
        return base
    }

    /// Whether `id`'s weights are already on disk and can be loaded without a
    /// network download. True when we can locate its `config.json` (in either the
    /// flat or HF-hub layout) alongside at least one `.safetensors` shard in the
    /// same directory. Never triggers a download — safe to call from the UI (e.g.
    /// to badge "downloaded" models in the picker) on every menu build.
    public nonisolated static func isModelDownloaded(id: String) -> Bool {
        guard let configURL = configJSONURL(forModelID: id) else { return false }
        let dir = configURL.deletingLastPathComponent()
        guard let contents = try? FileManager.default.contentsOfDirectory(atPath: dir.path)
        else { return false }
        return contents.contains { $0.hasSuffix(".safetensors") }
    }

    /// Locates a model's `config.json` across the two on-disk layouts we may have
    /// produced: the flat `<caches>/models/<repo-id>/` path (current loader) and
    /// the HuggingFace-hub `<caches>/huggingface/models--<slug>/snapshots/<rev>/`
    /// layout (older / hub-managed downloads).
    private nonisolated static func configJSONURL(forModelID id: String) -> URL? {
        let fm = FileManager.default
        let caches = fm.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())

        // 1. Flat layout (matches modelDirectory(forModelID:), where the loader
        //    actually writes text weights).
        let flat = caches
            .appendingPathComponent("models", isDirectory: true)
            .appendingPathComponent(id, isDirectory: true)
            .appendingPathComponent("config.json")
        if fm.fileExists(atPath: flat.path) { return flat }

        // 2. HF-hub layout: config.json lives under snapshots/<revision>/.
        let slug = id.replacingOccurrences(of: "/", with: "--")
        let hubRoot = caches
            .appendingPathComponent("huggingface", isDirectory: true)
            .appendingPathComponent("models--\(slug)", isDirectory: true)
        guard let enumerator = fm.enumerator(
            at: hubRoot,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else { return nil }
        for case let url as URL in enumerator where url.lastPathComponent == "config.json" {
            return url
        }
        return nil
    }

    /// `~/Library/Caches/models/<repo-id>/` — the flat layout the loader writes
    /// weights to (LocalImageGen's image models live alongside). Used by the
    /// download progress poller to measure on-disk bytes; must match where the
    /// files actually land or the progress bar stays at 0%.
    private func modelCacheDirectory() -> URL {
        Self.modelDirectory(forModelID: configuration.modelID)
    }

    /// On-disk directory for a model's weights: `~/Library/Caches/models/<repo-id>`.
    public nonisolated static func modelDirectory(forModelID id: String) -> URL {
        (FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory()))
            .appendingPathComponent("models", isDirectory: true)
            .appendingPathComponent(id, isDirectory: true)
    }

    private func startDiskPolling(
        directory: URL,
        expected: Int64,
        progress: (@Sendable (LoadState) -> Void)?
    ) {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                let bytes = Self.directorySize(at: directory)
                await self?.bumpBytes(bytes, expected: expected, progress: progress)
                try? await Task.sleep(nanoseconds: 500_000_000)
            }
        }
    }

    private func bumpBytes(
        _ bytes: Int64,
        expected: Int64,
        progress: (@Sendable (LoadState) -> Void)?
    ) {
        guard case .downloading(let oldFraction, _, _) = state else { return }
        let fractionFromBytes = expected > 0 ? min(Double(bytes) / Double(expected), 0.999) : 0
        let fraction = max(oldFraction, fractionFromBytes)
        state = .downloading(fraction: fraction, bytes: bytes, expected: expected)
        progress?(state)
    }

    private func bumpFraction(_ fraction: Double) {
        guard case .downloading(let oldFraction, let bytes, let expected) = state else { return }
        let merged = max(oldFraction, fraction)
        state = .downloading(fraction: merged, bytes: bytes, expected: expected)
    }

    private static func directorySize(at url: URL) -> Int64 {
        let fm = FileManager.default
        // NOTE: do NOT skip hidden files. HuggingFace streams in-progress
        // downloads into a hidden `.cache/huggingface/download/*.incomplete`
        // subdirectory and only moves them to the visible path on completion;
        // skipping hidden files would report 0 bytes for the entire download.
        guard let enumerator = fm.enumerator(
            at: url,
            includingPropertiesForKeys: [.totalFileAllocatedSizeKey, .fileSizeKey],
            options: [],
            errorHandler: nil
        ) else { return 0 }

        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            let values = try? fileURL.resourceValues(forKeys: [.totalFileAllocatedSizeKey, .fileSizeKey])
            if let s = values?.totalFileAllocatedSize {
                total += Int64(s)
            } else if let s = values?.fileSize {
                total += Int64(s)
            }
        }
        return total
    }
}

#endif
