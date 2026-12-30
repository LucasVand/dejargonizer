#!/usr/bin/env swift
// Live microphone dejargonizer for macOS using on-device Speech recognition and Core ML T5.
//
//   swift scripts/dejargonize_mic.swift
//
// Transcript words live in a rolling context window bounded by time and token budget.
// Stable phrases commit once at pauses, sentence boundaries, or size caps and are never
// rewritten; the current unfinished phrase re-simplifies into a live terminal preview line.

import AVFoundation
import Accelerate
import CoreML
import Darwin
import Foundation
import Speech

// MARK: - Configuration and CLI

struct Config {
    var modelDir = "artifacts/coreml"
    var locale = "en-US"
    var windowSeconds: Double = 20
    var maxChunkSeconds: Double = 10
    var pauseSeconds: Double = 0.5
    var vadThreshold: Double = 0.012
    var refreshSeconds: Double = 0.6
    var taskSeconds: Double = 45
    var computeUnits = "ane"
    var showOriginal = false
    var verbose = false
    var duration: Double = 0 // seconds; 0 = run until Ctrl+C
    var audioFile: String? = nil // optional audio source instead of microphone (for testing)
    var allowNetworkSpeech = false
    var selfTest = false
    var noBootstrap = false
    var help = false
}

let usageText = """
Usage: swift scripts/dejargonize_mic.swift [options]

Listens on the default microphone, transcribes on-device with Apple Speech, and rewrites
technical speech in plain English with the Core ML T5 model in artifacts/coreml.

Rolling context window:
  --window-seconds N       Rolling window horizon for uncommitted context (default: 20)
  --max-chunk-seconds N    Commit continuous speech at least every N seconds (default: 10)
  --pause-seconds N        Silence duration that ends a spoken phrase (default: 0.5)
  --vad-threshold N        Mic RMS level above which audio counts as speech (default: 0.012)
  --refresh-seconds N      Minimum seconds between live preview updates (default: 0.6)

Speech and model:
  --model-dir PATH         Core ML export directory (default: artifacts/coreml)
  --locale CODE            Speech recognition locale (default: en-US)
  --compute-units MODE     ane (default), gpu, cpu, or all
  --task-seconds N         Rotate speech tasks every N seconds to stay under OS limits (default: 45, max 55)
  --allow-network-speech   Permit server speech recognition if on-device is unavailable for locale

Output and testing:
  --show-original          Print the raw transcript below each simplified chunk
  --verbose                Log ASR partials, commits, and window activity to stderr
  --duration N             Stop automatically after N seconds (default: 0, until Ctrl+C)
  --audio-file PATH        Stream a WAV/AIFF/CAF file through the same pipeline instead of the mic
  --self-test              Run rolling-window and model checks without using the microphone
  --no-bootstrap           Run directly inside the Swift interpreter without precompiling
  -h, --help               Show this help

Press Ctrl+C once to transcribe and simplify the remaining buffered speech before quitting.
"""

func stderrWrite(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

func appError(_ message: String) -> NSError {
    NSError(domain: "Dejargonizer", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
}

func fail(_ message: String) -> Never {
    stderrWrite("error: " + message)
    exit(1)
}

func parseConfig(_ arguments: [String]) -> Config {
    var config = Config()
    var index = 0
    func value(for flag: String) -> String {
        index += 1
        guard index < arguments.count else { fail("Missing value for \(flag).\n\n\(usageText)") }
        return arguments[index]
    }
    func number(_ flag: String) -> Double {
        let raw = value(for: flag)
        guard let number = Double(raw), number.isFinite else { fail("\(flag) expects a number, got '\(raw)'") }
        return number
    }

    while index < arguments.count {
        let arg = arguments[index]
        switch arg {
        case "-h", "--help": config.help = true
        case "--model-dir": config.modelDir = value(for: arg)
        case "--locale": config.locale = value(for: arg)
        case "--window-seconds": config.windowSeconds = number(arg)
        case "--max-chunk-seconds": config.maxChunkSeconds = number(arg)
        case "--pause-seconds": config.pauseSeconds = number(arg)
        case "--vad-threshold": config.vadThreshold = number(arg)
        case "--refresh-seconds": config.refreshSeconds = number(arg)
        case "--task-seconds": config.taskSeconds = number(arg)
        case "--compute-units": config.computeUnits = value(for: arg)
        case "--show-original": config.showOriginal = true
        case "--verbose": config.verbose = true
        case "--duration": config.duration = number(arg)
        case "--audio-file": config.audioFile = value(for: arg)
        case "--allow-network-speech": config.allowNetworkSpeech = true
        case "--self-test": config.selfTest = true
        case "--no-bootstrap": config.noBootstrap = true
        default: fail("Unknown argument '\(arg)'.\n\n\(usageText)")
        }
        index += 1
    }

    guard ["ane", "gpu", "cpu", "all"].contains(config.computeUnits) else {
        fail("--compute-units must be one of: ane, gpu, cpu, all")
    }
    guard config.windowSeconds >= 2, config.maxChunkSeconds >= 1, config.pauseSeconds >= 0.2,
          config.vadThreshold > 0, config.refreshSeconds >= 0.2, config.taskSeconds >= 5, config.duration >= 0 else {
        fail("One or more duration/threshold options are out of range (see --help).")
    }
    if config.taskSeconds > 55 { config.taskSeconds = 55 }
    if config.maxChunkSeconds > config.windowSeconds { config.maxChunkSeconds = config.windowSeconds }
    return config
}

// MARK: - Small utilities

func fnv1a(_ text: String) -> String {
    var hash: UInt64 = 0xcbf29ce484222325
    for byte in text.utf8 {
        hash ^= UInt64(byte)
        hash &*= 0x100000001b3
    }
    return String(format: "%016llx", hash)
}

func cacheRoot() -> URL {
    FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Caches/dejargonizer", isDirectory: true)
}

/// Pure token estimate for budgeting the rolling window without touching tokenizer pipes.
func estimateTokens(_ text: String) -> Int {
    text.split(whereSeparator: { $0.isWhitespace }).reduce(0) { $0 + max(1, Int((Double($1.count) / 3.6).rounded(.up))) }
}

func normalizeWord(_ word: String) -> String {
    word.lowercased().trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
}

/// Join ASR words into natural text without spaces before punctuation.
func joinWords(_ words: [String]) -> String {
    let noSpaceBefore = Set(".,!?;:%)]}")
    var result = ""
    for raw in words {
        let word = raw.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        if word.isEmpty { continue }
        if result.isEmpty {
            result = word
        } else if let first = word.first, noSpaceBefore.contains(first), word.count == 1 {
            result.append(first)
        } else if result.hasSuffix("(") || result.hasSuffix("[") || result.hasSuffix("{") || word.hasPrefix("'") {
            result += word
        } else {
            result += " " + word
        }
    }
    return result
}

func isSentenceEnding(_ text: String) -> Bool {
    let trimmed = text.trimmingCharacters(in: .whitespaces).lowercased()
    guard !trimmed.hasSuffix(".com"), let last = trimmed.last else { return false }
    return last == "." || last == "?" || last == "!"
}

func copyPCMBuffer(_ buffer: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
    guard buffer.frameLength > 0,
          let copy = AVAudioPCMBuffer(pcmFormat: buffer.format, frameCapacity: buffer.frameLength) else {
        return nil
    }
    // Set frameLength BEFORE reading dst mDataByteSize: a fresh buffer has byteSize 0 until then.
    copy.frameLength = buffer.frameLength
    let src = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: buffer.audioBufferList))
    let dst = UnsafeMutableAudioBufferListPointer(copy.mutableAudioBufferList)
    for i in 0..<min(src.count, dst.count) {
        let count = min(src[i].mDataByteSize, dst[i].mDataByteSize)
        if count > 0, let source = src[i].mData, let target = dst[i].mData {
            memcpy(target, source, Int(count))
        }
    }
    return copy
}

/// Offset (seconds from buffer start) of the end of the last loud ~50 ms sub-window,
/// or nil when the buffer is entirely silent. Pure silence buffers leave `lastSpeechAudioTime`
/// untouched so silence intervals accumulate across consecutive buffers.
func lastVoiceEndOffset(in buffer: AVAudioPCMBuffer, threshold: Float) -> TimeInterval? {
    let total = Int(buffer.frameLength)
    let sampleRate = buffer.format.sampleRate
    guard total > 0, sampleRate > 0 else { return nil }
    let step = max(1, Int(sampleRate * 0.05))
    var offset = total
    while offset > 0 {
        let start = max(0, offset - step)
        let count = offset - start
        var rms: Float = 0
        if buffer.format.commonFormat == .pcmFormatFloat32, let channel = buffer.floatChannelData {
            vDSP_rmsqv(channel[0].advanced(by: start), 1, &rms, vDSP_Length(count))
        } else if let data = buffer.int16ChannelData {
            let channel = data[0]
            var sum: Float = 0
            for i in start..<offset { let v = Float(channel[i]) / 32768; sum += v * v }
            rms = sqrtf(sum / Float(count))
        }
        if rms >= threshold { return Double(offset) / sampleRate }
        offset = start
    }
    return nil
}

@available(*, deprecated)
func legacyInstallTap(_ input: AVAudioInputNode, format: AVAudioFormat, block: @escaping AVAudioNodeTapBlock) {
    input.installTap(onBus: 0, bufferSize: 1024, format: format, block: block)
}

func installMicTap(_ input: AVAudioInputNode, format: AVAudioFormat, block: @escaping AVAudioNodeTapBlock) throws {
    if #available(macOS 27.0, *) {
        try input.__installTap(onBus: 0, bufferSize: 1024, format: format, error: (), block: block)
    } else {
        legacyInstallTap(input, format: format, block: block)
    }
}

func terminalColumns(fd: Int32) -> Int {
    var ws = winsize()
    if ioctl(fd, TIOCGWINSZ, &ws) == 0, ws.ws_col > 0 { return Int(ws.ws_col) }
    return 100
}

func truncateToColumns(_ text: String, columns: Int) -> String {
    guard columns > 4, text.count > columns else { return text }
    return String(text.prefix(columns - 1)) + "…"
}

// MARK: - Self-bootstrap (embedded Info.plist + ad-hoc signature + -O build)

/// Command-line interpreters have no bundle identifier or Info.plist, which makes macOS attach
/// mic/speech permissions to the terminal (or tmux). Compile once into a cached, ad-hoc signed
/// binary with an embedded Info.plist for a stable permission identity and fast startup.
func bootstrapIfNeeded(config: Config) -> Bool {
    if config.help || config.selfTest || config.noBootstrap { return false }
    if ProcessInfo.processInfo.environment["DEJARGONIZER_BOOTSTRAPPED"] == "1" { return false }

    let sourceURL = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
    guard sourceURL.pathExtension == "swift", FileManager.default.fileExists(atPath: sourceURL.path),
          let sourceText = try? String(contentsOf: sourceURL, encoding: .utf8) else {
        return false // Already running a compiled binary.
    }

    let binDir = cacheRoot().appendingPathComponent("bin", isDirectory: true)
    try? FileManager.default.createDirectory(at: binDir, withIntermediateDirectories: true)
    let binaryURL = binDir.appendingPathComponent("dejargonize-mic-\(fnv1a(sourceText + "|bootstrap-v1"))")

    if !FileManager.default.isExecutableFile(atPath: binaryURL.path) {
        stderrWrite("Building optimized dejargonizer binary (cached for future runs)…")
        let stamp = UUID().uuidString
        let plistURL = binDir.appendingPathComponent("Info-\(stamp).plist")
        let tempBinaryURL = binDir.appendingPathComponent("dejargonize-mic-\(stamp)")
        let plist = """
        <?xml version="1.0" encoding="UTF-8"?>
        <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
        <plist version="1.0">
        <dict>
          <key>CFBundleIdentifier</key><string>com.dejargonizer.live</string>
          <key>CFBundleName</key><string>dejargonize-mic</string>
          <key>CFBundleExecutable</key><string>dejargonize-mic</string>
          <key>CFBundlePackageType</key><string>APPL</string>
          <key>CFBundleShortVersionString</key><string>1.0</string>
          <key>CFBundleVersion</key><string>1</string>
          <key>NSMicrophoneUsageDescription</key>
          <string>Dejargonizer uses the microphone to transcribe and simplify technical speech in real time.</string>
          <key>NSSpeechRecognitionUsageDescription</key>
          <string>Dejargonizer uses on-device speech recognition to transcribe microphone audio locally.</string>
        </dict>
        </plist>
        """
        do {
            try plist.write(to: plistURL, atomically: true, encoding: .utf8)
            defer {
                try? FileManager.default.removeItem(at: plistURL)
                try? FileManager.default.removeItem(at: tempBinaryURL)
            }

            let compile = Process()
            compile.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            compile.arguments = [
                "swiftc", "-O", sourceURL.path, "-o", tempBinaryURL.path,
                "-Xlinker", "-sectcreate", "-Xlinker", "__TEXT",
                "-Xlinker", "__info_plist", "-Xlinker", plistURL.path,
            ]
            try compile.run()
            compile.waitUntilExit()
            guard compile.terminationStatus == 0 else {
                fail("swiftc failed while building the launcher binary (exit \(compile.terminationStatus)).")
            }

            let sign = Process()
            sign.executableURL = URL(fileURLWithPath: "/usr/bin/codesign")
            sign.arguments = ["--force", "--sign", "-", tempBinaryURL.path]
            sign.standardError = FileHandle.nullDevice // Suppress harmless "replacing existing signature" notice.
            try sign.run()
            sign.waitUntilExit()
            guard sign.terminationStatus == 0 else { fail("codesign failed (exit \(sign.terminationStatus)).") }

            if FileManager.default.fileExists(atPath: binaryURL.path) { try FileManager.default.removeItem(at: binaryURL) }
            try FileManager.default.moveItem(at: tempBinaryURL, to: binaryURL)
        } catch {
            fail("Could not build launcher binary: \(error.localizedDescription)")
        }
    }

    setenv("DEJARGONIZER_BOOTSTRAPPED", "1", 1)
    var argv: [UnsafeMutablePointer<CChar>?] = ([binaryURL.path] + Array(CommandLine.arguments.dropFirst())).map { strdup($0) } + [nil]
    defer { for pointer in argv { free(pointer) } }
    if execv(binaryURL.path, &argv) != 0 {
        stderrWrite("warning: execv failed (\(String(cString: strerror(errno)))), continuing in current process.")
        return false
    }
    return true
}

// MARK: - Persistent SentencePiece processes (~0.05 ms per call vs ~150 ms per spawn)

final class LineProcess {
    private let tool: String
    private var executableURL: URL
    private var launchArguments: [String]
    private var process: Process?
    private var input: FileHandle?
    private var output: FileHandle?
    private var pending = Data()

    init(tool: String, arguments: [String]) throws {
        self.tool = tool
        let candidates = ["/opt/homebrew/bin/\(tool)", "/usr/local/bin/\(tool)"]
        if let direct = candidates.first(where: { FileManager.default.isExecutableFile(atPath: $0) }) {
            executableURL = URL(fileURLWithPath: direct)
            launchArguments = arguments
        } else {
            executableURL = URL(fileURLWithPath: "/usr/bin/env")
            launchArguments = [tool] + arguments
        }
        try launch()
    }

    private func launch() throws {
        let process = Process(), inputPipe = Pipe(), outputPipe = Pipe()
        process.executableURL = executableURL
        process.arguments = launchArguments
        process.standardInput = inputPipe
        process.standardOutput = outputPipe
        process.standardError = FileHandle.standardError // Never fill an undrained stderr pipe.
        do {
            try process.run()
        } catch {
            throw appError("Could not start \(tool). Install it with: brew install sentencepiece")
        }
        self.process = process
        self.input = inputPipe.fileHandleForWriting
        self.output = outputPipe.fileHandleForReading
        self.pending = Data()
    }

    private struct EOF: Error {}

    func query(_ line: String) throws -> String {
        // Line protocol: never allow embedded newlines to desynchronize request/response pairs.
        let clean = line.replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "\r", with: " ")
        for attempt in 0..<2 {
            do {
                guard let input, let output, process?.isRunning == true else { throw EOF() }
                input.write(Data((clean + "\n").utf8))
                while true {
                    if let newline = pending.firstIndex(of: 10) {
                        let bytes = pending.subdata(in: pending.startIndex..<newline)
                        pending.removeSubrange(pending.startIndex...newline)
                        return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                    let chunk = output.availableData
                    if chunk.isEmpty { throw EOF() }
                    pending.append(chunk)
                }
            } catch is EOF {
                close()
                if attempt == 1 { break }
                try launch()
            }
        }
        throw appError("\(tool) exited unexpectedly (check tokenizer/spiece.model and brew install sentencepiece).")
    }

    func close() {
        try? input?.close()
        if let process, process.isRunning {
            process.terminate()
            process.waitUntilExit()
        }
        input = nil
        output = nil
        process = nil
    }
}

final class SentencePieceTokenizer {
    private let encoder: LineProcess
    private let decoder: LineProcess

    init(modelPath: String) throws {
        encoder = try LineProcess(tool: "spm_encode", arguments: ["--model=\(modelPath)", "--output_format=id"])
        decoder = try LineProcess(tool: "spm_decode", arguments: ["--model=\(modelPath)", "--input_format=id"])
        _ = try encoder.query("simplify: warm up") // Warm pipes and model load before listening starts.
    }

    func encodeIDs(_ text: String) throws -> [Int] {
        try encoder.query(text).split(whereSeparator: { $0.isWhitespace }).compactMap { Int($0) }
    }

    func decodeIDs(_ ids: [Int]) throws -> String {
        guard !ids.isEmpty else { return "" }
        return try decoder.query(ids.map(String.init).joined(separator: " "))
    }

    func close() {
        encoder.close()
        decoder.close()
    }
}

// MARK: - Core ML T5 simplifier (used only on the inference queue)

final class Simplifier {
    private struct Generation: Decodable {
        let prefix: String
        let source_length, target_length, start_id, eos_id, pad_id: Int
    }

    let windowTokenBudget: Int
    let chunkTokenBudget: Int

    private let settings: Generation
    private let tokenizer: SentencePieceTokenizer
    private let encoder: MLModel
    private let decoder: MLModel
    private let inputIds: MLMultiArray
    private let attentionMask: MLMultiArray
    private let decoderIds: MLMultiArray
    private let position: MLMultiArray

    init(modelDir: String, computeUnits: String) throws {
        let root = URL(fileURLWithPath: modelDir).standardizedFileURL
        let fm = FileManager.default
        guard fm.fileExists(atPath: root.appendingPathComponent("generation.json").path) else {
            throw appError("Missing \(root.path)/generation.json. Run: export-coreml --checkpoint <model> --output-dir \(modelDir)")
        }
        let spmModel = root.appendingPathComponent("tokenizer/spiece.model").path
        guard fm.fileExists(atPath: spmModel) else {
            throw appError("Missing \(spmModel). Export the tokenizer with export-coreml first.")
        }

        settings = try JSONDecoder().decode(Generation.self, from: Data(contentsOf: root.appendingPathComponent("generation.json")))
        guard settings.source_length >= 16, settings.target_length >= 32 else {
            throw appError("Exported source/target lengths are too small for streaming.")
        }
        tokenizer = try SentencePieceTokenizer(modelPath: spmModel)

        // Keep chunk size below target_length so rewrites never truncate mid-sentence.
        chunkTokenBudget = max(24, min(Int(Double(settings.target_length) * 0.62), settings.target_length - 16))
        windowTokenBudget = min(settings.source_length - 16, chunkTokenBudget * 2)

        let mlConfig = MLModelConfiguration()
        switch computeUnits {
        case "gpu": mlConfig.computeUnits = .cpuAndGPU
        case "cpu": mlConfig.computeUnits = .cpuOnly
        case "all": mlConfig.computeUnits = .all
        default: mlConfig.computeUnits = .cpuAndNeuralEngine
        }

        // Cache compiled .mlmodelc bundles so subsequent startups load in ~0.15s instead of ~6s.
        let cacheDir = cacheRoot().appendingPathComponent("coreml/\(Self.cacheKey(for: root))", isDirectory: true)
        try fm.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        encoder = try Self.loadModel(named: "Encoder", root: root, cacheDir: cacheDir, configuration: mlConfig)
        decoder = try Self.loadModel(named: "Decoder", root: root, cacheDir: cacheDir, configuration: mlConfig)

        let sourceShape: [NSNumber] = [1, NSNumber(value: settings.source_length)]
        inputIds = try MLMultiArray(shape: sourceShape, dataType: .int32)
        attentionMask = try MLMultiArray(shape: sourceShape, dataType: .int32)
        decoderIds = try MLMultiArray(shape: [1, NSNumber(value: settings.target_length)], dataType: .int32)
        position = try MLMultiArray(shape: [1], dataType: .int32)
    }

    private static func cacheKey(for root: URL) -> String {
        var parts = [root.path]
        for name in ["Encoder", "Decoder"] {
            let base = root.appendingPathComponent("\(name).mlpackage")
            for relative in ["Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/weights/weight.bin"] {
                let path = base.appendingPathComponent(relative).path
                if let attrs = try? FileManager.default.attributesOfItem(atPath: path) {
                    parts.append("\(path):\(attrs[.size] ?? 0):\(attrs[.modificationDate] ?? Date.distantPast)")
                } else {
                    parts.append(base.path)
                }
            }
        }
        return fnv1a(parts.joined(separator: "|"))
    }

    private static func loadModel(named name: String, root: URL, cacheDir: URL, configuration: MLModelConfiguration) throws -> MLModel {
        let fm = FileManager.default
        let cached = cacheDir.appendingPathComponent("\(name).mlmodelc")
        if fm.fileExists(atPath: cached.path) {
            if let model = try? MLModel(contentsOf: cached, configuration: configuration) { return model }
            try? fm.removeItem(at: cached)
        }
        let compiled = try MLModel.compileModel(at: root.appendingPathComponent("\(name).mlpackage"))
        defer { try? fm.removeItem(at: compiled) }
        if fm.fileExists(atPath: cached.path) { try? fm.removeItem(at: cached) }
        try fm.copyItem(at: compiled, to: cached)
        return try MLModel(contentsOf: cached, configuration: configuration)
    }

    private func predict(_ model: MLModel, _ inputs: [String: MLMultiArray], key: String) throws -> MLMultiArray {
        let result = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
        guard let array = result.featureValue(for: key)?.multiArrayValue else {
            throw appError("Model did not return \(key)")
        }
        return array
    }

    func simplify(_ text: String) throws -> String {
        let line = text.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        if line.isEmpty { return "" }
        let c = settings
        let pieces = try tokenizer.encodeIDs(c.prefix + line)
        var ids = Array(pieces.prefix(c.source_length - 1))
        ids.append(c.eos_id)
        let tokenCount = ids.count

        let inputPtr = inputIds.dataPointer.assumingMemoryBound(to: Int32.self)
        let maskPtr = attentionMask.dataPointer.assumingMemoryBound(to: Int32.self)
        for i in 0..<c.source_length {
            inputPtr[i] = Int32(i < tokenCount ? ids[i] : c.pad_id)
            maskPtr[i] = i < tokenCount ? 1 : 0
        }

        let hidden = try predict(encoder, ["input_ids": inputIds, "attention_mask": attentionMask], key: "hidden_states")
        let finiteHidden = hidden.withUnsafeBufferPointer(ofType: Float.self) { buffer -> Bool in
            for value in buffer where !value.isFinite { return false }
            return true
        }
        if !finiteHidden { throw appError("Encoder returned non-finite hidden states") }

        let decoderPtr = decoderIds.dataPointer.assumingMemoryBound(to: Int32.self)
        let posPtr = position.dataPointer.assumingMemoryBound(to: Int32.self)
        for i in 0..<c.target_length { decoderPtr[i] = Int32(c.pad_id) }
        decoderPtr[0] = Int32(c.start_id)

        var outputIDs: [Int] = []
        for i in 0..<c.target_length {
            posPtr[0] = Int32(i)
            let logits = try predict(decoder, [
                "decoder_ids": decoderIds, "hidden_states": hidden,
                "attention_mask": attentionMask, "position": position,
            ], key: "logits")

            // T5-small has 32,000 SentencePiece tokens; skip pad/eos/unk (0..<3).
            let limit = min(logits.count, 32000)
            let next: Int = try logits.withUnsafeBufferPointer(ofType: Float.self) { scores -> Int in
                var best = 0
                var bestScore = -Float.infinity
                for index in 0..<limit where scores[index] > bestScore {
                    bestScore = scores[index]
                    best = index
                }
                guard bestScore.isFinite else { throw appError("Decoder returned non-finite logits") }
                return best
            }
            if next == c.eos_id { break }
            if next >= 3 { outputIDs.append(next) }
            if i + 1 < c.target_length { decoderPtr[i + 1] = Int32(next) }
        }

        return try tokenizer.decodeIDs(outputIDs).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func close() {
        tokenizer.close()
    }
}

// MARK: - Rolling transcript window

struct SpeechChunk {
    let text: String
    let boundaries: [Int: Int] // taskID -> exclusive upper word index covered by this chunk
}

/// Bounded rolling context of uncommitted words.
///
/// On-device macOS Speech returns zero segment timestamps on partial hypotheses and shifts
/// segment boundaries between partials. We therefore split `formattedString` on whitespace
/// and track a per-task covered prefix that is re-aligned by anchor text on each hypothesis,
/// rather than assuming word positions never move. Overlap between rotating tasks is removed
/// from the newer task's primer, so already-emitted words are never repeated and never lost.
final class RollingTranscriptWindow {
    private struct Item {
        let taskID: Int
        let wordIndex: Int
        let text: String
        var addedAt: TimeInterval
        let confirmedByPrefix: Bool
    }

    let windowSeconds: TimeInterval
    let maxWindowTokens: Int
    let pauseSeconds: TimeInterval
    let tokenCounter: (String) -> Int

    private var items: [Item] = []
    private var coveredCount: [Int: Int] = [:]
    private var anchorWords: [Int: [String]] = [:] // last covered words per task for realignment
    private var latestWords: [Int: [String]] = [:]
    private var primerInitialized: Set<Int> = []
    private var previousWords: [Int: [String]] = [:]
    private var finishedTasks: Set<Int> = []
    private var fullyCoveredTasks: Set<Int> = []
    private var lastSeenAt: [Int: TimeInterval] = [:]
    private var committedTail: [String] = []

    init(windowSeconds: TimeInterval, maxWindowTokens: Int, pauseSeconds: TimeInterval, tokenCounter: @escaping (String) -> Int) {
        self.windowSeconds = windowSeconds
        self.maxWindowTokens = maxWindowTokens
        self.pauseSeconds = pauseSeconds
        self.tokenCounter = tokenCounter
    }

    var isEmpty: Bool { items.isEmpty }

    func activeText() -> String { joinWords(items.map(\.text)) }

    func ingest(taskID: Int, rawWords: [String], isFinal: Bool, referenceTime now: TimeInterval) {
        guard !finishedTasks.contains(taskID), !fullyCoveredTasks.contains(taskID) else { return }
        lastSeenAt[taskID] = now
        let words = rawWords.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }

        let previous = previousWords[taskID] ?? []
        var commonPrefix = 0
        while commonPrefix < words.count, commonPrefix < previous.count,
              normalizeWord(words[commonPrefix]) == normalizeWord(previous[commonPrefix]) {
            commonPrefix += 1
        }
        previousWords[taskID] = words
        latestWords[taskID] = words

        let base: Int
        if !primerInitialized.contains(taskID) {
            // First hypothesis of this task: skip primer words already present at committed output's tail.
            let maxD = min(min(8, words.count), committedTail.count)
            var overlap = 0
            if maxD > 0 {
                for k in stride(from: maxD, through: 1, by: -1)
                where committedTail.suffix(k).elementsEqual(words.prefix(k).map(normalizeWord)) {
                    overlap = k
                    break
                }
            }
            primerInitialized.insert(taskID)
            base = overlap
            setCoverage(taskID, count: overlap)
        } else {
            base = alignedBase(taskID, words: words)
            setCoverage(taskID, count: base)
        }

        var fresh: [Item] = []
        for wordIndex in base..<words.count {
            fresh.append(Item(taskID: taskID, wordIndex: wordIndex, text: words[wordIndex], addedAt: now,
                              confirmedByPrefix: wordIndex < commonPrefix))
        }
        // Preserve original observation times for words that were already visible.
        let oldItems = items.filter { $0.taskID == taskID }
        items.removeAll { $0.taskID == taskID }
        for i in fresh.indices where i < oldItems.count {
            if normalizeWord(oldItems[i].text) == normalizeWord(fresh[i].text) {
                fresh[i].addedAt = oldItems[i].addedAt
            }
        }
        items.append(contentsOf: fresh)
        items.sort { $0.taskID == $1.taskID ? $0.wordIndex < $1.wordIndex : $0.taskID < $1.taskID }
        if isFinal { finishedTasks.insert(taskID) }
        dedupeJunctions()
        prune(referenceTime: now)
    }

    func markTaskFinished(_ taskID: Int, referenceTime now: TimeInterval) {
        finishedTasks.insert(taskID)
        lastSeenAt[taskID] = now
        cleanupCoverage()
    }

    func commit(_ chunk: SpeechChunk) {
        for (taskID, upper) in chunk.boundaries { setCoverage(taskID, count: upper) }
        items.removeAll { $0.wordIndex < (coveredCount[$0.taskID] ?? 0) }
        let words = chunk.text.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        committedTail.append(contentsOf: words.map(normalizeWord).filter { !$0.isEmpty })
        if committedTail.count > 24 { committedTail.removeFirst(committedTail.count - 24) }
        cleanupCoverage()
    }

    private static let danglingWords: Set<String> = [
        "the", "a", "an", "of", "in", "on", "to", "and", "or", "for", "with", "by",
        "from", "into", "about", "at", "as", "that", "which", "is", "are", "was", "were",
    ]

    func nextChunk(now: TimeInterval, silenceDuration: TimeInterval, textStableDuration: TimeInterval,
                   maxChunkSeconds: TimeInterval, maxChunkTokens: Int) -> SpeechChunk? {
        guard !items.isEmpty else { return nil }

        if silenceDuration >= pauseSeconds {
            if items.allSatisfy({ finishedTasks.contains($0.taskID) }) { return makeChunk(count: items.count) }
            let longSilence = silenceDuration >= max(pauseSeconds * 2.5, 1.6)
            if !longSilence, textStableDuration < 0.25 { return nil }

            var count = items.count
            if !longSilence {
                // Never cut right after a dangling word like "in an" or "of".
                while count > 0, Self.danglingWords.contains(normalizeWord(items[count - 1].text)) {
                    count -= 1
                }
            }

            let candidate = items.prefix(count)
            let hasSentenceEnd = candidate.contains { isSentenceEnding($0.text) }
            let enoughContent = count >= 5 || hasSentenceEnd

            // Brief pauses with only 1-4 words are usually thinking breaths inside one sentence;
            // hold them in context until speech continues or a real turn pause (>=1.6s) occurs.
            if !enoughContent, !longSilence { return nil }
            guard count > 0 else { return nil }
            return makeChunk(count: count)
        }

        var lastSentence = -1
        var lastConfirmed = -1
        for i in items.indices where isConfirmed(items[i]) {
            lastConfirmed = i
            if isSentenceEnding(items[i].text) { lastSentence = i }
        }
        let elapsed = now - items[0].addedAt
        let fullTokens = tokenCounter(activeText())
        let hitCap = elapsed >= maxChunkSeconds || fullTokens >= maxChunkTokens

        if !hitCap { return lastSentence >= 0 ? makeChunk(count: lastSentence + 1) : nil }
        guard lastConfirmed >= 0 else { return nil }

        let minCandidate = lastConfirmed * 55 / 100
        var bestIndex = lastConfirmed
        var bestScore = -Double.infinity
        for j in minCandidate...lastConfirmed {
            let text = items[j].text
            let norm = normalizeWord(text)
            let endsPunct = text.last.map { ",;:".contains($0) } ?? false
            var score = 10 * Double(j) / Double(max(1, lastConfirmed))
            if isSentenceEnding(text) { score += 60 } else if endsPunct { score += 18 }
            if Self.danglingWords.contains(norm), !endsPunct { score -= 12 }
            if j + 1 < items.count, Self.danglingWords.contains(normalizeWord(items[j + 1].text)), !endsPunct { score -= 12 }
            if score > bestScore { bestScore = score; bestIndex = j }
        }

        // Avoid stranding a tiny 1-2 word orphan ("task") for the next chunk.
        var chosenCount = bestIndex + 1
        if items.count - chosenCount <= 2 { chosenCount = min(items.count, lastConfirmed + 1) }
        return makeChunk(count: chosenCount)
    }

    func drainRemaining() -> SpeechChunk? {
        guard !items.isEmpty else { return nil }
        return makeChunk(count: items.count)
    }

    private func makeChunk(count: Int) -> SpeechChunk {
        var bounds: [Int: Int] = [:]
        let slice = items.prefix(count)
        for item in slice { bounds[item.taskID] = max(bounds[item.taskID] ?? 0, item.wordIndex + 1) }
        return SpeechChunk(text: joinWords(slice.map(\.text)), boundaries: bounds)
    }

    private func isConfirmed(_ item: Item) -> Bool {
        item.confirmedByPrefix || finishedTasks.contains(item.taskID)
            || item.wordIndex < (latestWords[item.taskID]?.count ?? 1) - 1
    }

    private func setCoverage(_ taskID: Int, count: Int) {
        coveredCount[taskID] = max(coveredCount[taskID] ?? 0, count)
        if let words = latestWords[taskID] {
            let upper = min(words.count, coveredCount[taskID]!)
            let lower = max(0, upper - 12)
            anchorWords[taskID] = lower < upper ? Array(words[lower..<upper]) : []
        }
    }

    /// Aligns the covered prefix anchor against the new hypothesis so insertions, deletions,
    /// or punctuation re-tokenization before the frontier do not shift what counts as covered.
    private func alignedBase(_ taskID: Int, words: [String]) -> Int {
        let previousBase = min(coveredCount[taskID] ?? 0, words.count)
        guard let anchor = anchorWords[taskID], !anchor.isEmpty else { return previousBase }
        let maxK = min(8, anchor.count)
        var bestBase = previousBase
        var bestScore = Int.min

        for k in stride(from: maxK, through: 1, by: -1) {
            let target = anchor.suffix(k).map(normalizeWord)
            guard words.count >= k else { continue }
            for start in 0...(words.count - k) {
                var matched = true
                for j in 0..<k where normalizeWord(words[start + j]) != target[j] { matched = false; break }
                if matched {
                    let candidateBase = start + k
                    // Strongly prefer matching more anchor words and staying near previous position.
                    let score = k * 100 - abs(candidateBase - previousBase) * 2
                    if score > bestScore { bestScore = score; bestBase = candidateBase }
                }
            }
        }
        return min(max(0, bestBase), words.count)
    }

    /// Removes repeated words at task boundaries by advancing the NEWER task's covered prefix
    /// over its primer overlap (preserving older task's words and contiguous per-task ranges).
    private func dedupeJunctions() {
        let taskIDs = Array(Set(items.map(\.taskID))).sorted()
        guard taskIDs.count > 1 else { return }
        for pairIndex in 0..<(taskIDs.count - 1) {
            let older = taskIDs[pairIndex], newer = taskIDs[pairIndex + 1]
            let oldItems = items.filter { $0.taskID == older }
            let newItems = items.filter { $0.taskID == newer }
            let maxD = min(min(6, oldItems.count), newItems.count)
            guard maxD > 0 else { continue }
            for d in stride(from: maxD, through: 1, by: -1)
            where oldItems.suffix(d).map(\.text).map(normalizeWord) == newItems.prefix(d).map(\.text).map(normalizeWord) {
                // Advance newer task's coverage by d relative to its first item in window.
                let firstWordIndex = newItems[0].wordIndex
                setCoverage(newer, count: firstWordIndex + d)
                break
            }
        }
        items.removeAll { $0.wordIndex < (coveredCount[$0.taskID] ?? 0) }
        cleanupCoverage()
    }

    func prune(referenceTime now: TimeInterval) {
        let cutoff = now - windowSeconds
        let remainingAfterAge = items.filter { item in
            if item.addedAt < cutoff {
                setCoverage(item.taskID, count: item.wordIndex + 1)
                return false
            }
            return true
        }
        items = remainingAfterAge

        while !items.isEmpty, tokenCounter(activeText()) > maxWindowTokens {
            let first = items.removeFirst()
            setCoverage(first.taskID, count: first.wordIndex + 1)
        }
        cleanupCoverage()

        // Bound bookkeeping for long sessions; fullyCoveredTasks remembers old task IDs forever
        // (one small integer per ~45s task, negligible memory even over days).
        let retention = max(windowSeconds * 3, 120)
        for (taskID, seen) in lastSeenAt where finishedTasks.contains(taskID) && now - seen > retention {
            lastSeenAt.removeValue(forKey: taskID)
            finishedTasks.remove(taskID)
            previousWords.removeValue(forKey: taskID)
            latestWords.removeValue(forKey: taskID)
            primerInitialized.remove(taskID)
            anchorWords.removeValue(forKey: taskID)
            coveredCount.removeValue(forKey: taskID)
            fullyCoveredTasks.insert(taskID)
        }
    }

    private func cleanupCoverage() {
        let activeTaskIDs = Set(items.map(\.taskID))
        for taskID in finishedTasks where !activeTaskIDs.contains(taskID) {
            fullyCoveredTasks.insert(taskID)
            coveredCount.removeValue(forKey: taskID)
        }
    }
}

// MARK: - Live session (audio capture, streaming ASR, rolling window, incremental display)

final class LiveSession {
    private struct ActiveTask {
        let id: Int
        let request: SFSpeechAudioBufferRecognitionRequest
        let task: SFSpeechRecognitionTask // Retained strongly until task cleanup.
        var drainDeadline: Date?
    }

    private let config: Config
    private let queue = DispatchQueue(label: "dejargonizer.session")
    private let inferenceQueue = DispatchQueue(label: "dejargonizer.inference")
    private let fileFeedQueue = DispatchQueue(label: "dejargonizer.file-feed")

    private var simplifier: Simplifier!
    private var recognizer: SFSpeechRecognizer!
    private var window: RollingTranscriptWindow!

    private var engine: AVAudioEngine?
    private var tapInstalled = false
    private var sampleRate: Double = 48000
    private var audioClock: TimeInterval = 0
    private var lastSpeechAudioTime: TimeInterval = -10
    private var micPeakRMS: Float = 0
    private var lastVerboseLevelLog: TimeInterval = 0
    private var warnedSilentMic = false
    private var ring: [(startTime: TimeInterval, buffer: AVAudioPCMBuffer)] = []

    private var currentTask: ActiveTask?
    private var previousTasks: [Int: ActiveTask] = [:]
    private var endedAudio: Set<Int> = []
    private var nextTaskID = 1
    private var taskCreatedAudioTime: [Int: TimeInterval] = [:]
    private var consecutiveEarlyFailures = 0

    private var timer: DispatchSourceTimer?
    private var signalSources: [DispatchSourceSignal] = []
    private let stopLock = NSLock()
    private var fileFeedStopped = false

    private var isDraining = false
    private var drainStartedAt = Date.distantPast
    private var lastWindowChangeAt = Date()
    private var finished = false
    private var interruptCount = 0
    private var commitInFlight = false
    private var commitEpoch = 0 // increments on each committed chunk to invalidate stale previews
    private var previewInFlight = false
    private var lastPreviewInput = ""
    private var lastRefreshAt: TimeInterval = -100
    private var liveLineVisible = false
    private var startedAt = Date()
    private var committedChunks = 0

    private lazy var stderrIsTTY = isatty(STDERR_FILENO) != 0
    private lazy var stdoutIsTTY = isatty(STDOUT_FILENO) != 0

    init(config: Config) { self.config = config }

    private func note(_ message: String) {
        clearLivePreview()
        stderrWrite(message)
    }

    func run() {
        do {
            try requestPermissions()
            try setupRecognizer()
            let loadStart = Date()
            let modelDir = config.modelDir, units = config.computeUnits
            let loaded = try inferenceQueue.sync { try Simplifier(modelDir: modelDir, computeUnits: units) }
            simplifier = loaded
            window = RollingTranscriptWindow(
                windowSeconds: config.windowSeconds, maxWindowTokens: loaded.windowTokenBudget,
                pauseSeconds: config.pauseSeconds, tokenCounter: estimateTokens
            )
            self.note(String(format: "Model ready in %.2fs (%@). Rolling context: %.0fs window, max %.0fs per chunk.",
                               Date().timeIntervalSince(loadStart), config.computeUnits, config.windowSeconds, config.maxChunkSeconds))

            startedAt = Date()
            if let path = config.audioFile { try startAudioFile(path) } else { try startMicrophone() }

            installSignals()
            let timer = DispatchSource.makeTimerSource(queue: queue)
            timer.schedule(deadline: .now() + 0.1, repeating: 0.1)
            timer.setEventHandler { [weak self] in self?.tick() }
            timer.resume()
            self.timer = timer
            RunLoop.main.run()
        } catch {
            fail(error.localizedDescription)
        }
    }

    private func requestPermissions() throws {
        let speechSemaphore = DispatchSemaphore(value: 0)
        var speechStatus = SFSpeechRecognizer.authorizationStatus()
        if speechStatus == .notDetermined {
            SFSpeechRecognizer.requestAuthorization { status in
                speechStatus = status
                speechSemaphore.signal()
            }
            _ = speechSemaphore.wait(timeout: .now() + 120)
        }
        guard speechStatus == .authorized else {
            throw appError("Speech recognition permission is not granted. Enable it in System Settings → Privacy & Security → Speech Recognition (for your terminal or dejargonize-mic), then rerun.")
        }

        guard config.audioFile == nil else { return } // File tests do not need the microphone.
        if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
            let micSemaphore = DispatchSemaphore(value: 0)
            var granted = false
            AVCaptureDevice.requestAccess(for: .audio) { value in
                granted = value
                micSemaphore.signal()
            }
            _ = micSemaphore.wait(timeout: .now() + 120)
            guard granted else {
                throw appError("Microphone access was not granted. Enable it in System Settings → Privacy & Security → Microphone, then rerun.")
            }
        } else if AVCaptureDevice.authorizationStatus(for: .audio) != .authorized {
            throw appError("Microphone access is denied/restricted. Enable it in System Settings → Privacy & Security → Microphone, then rerun.")
        }
    }

    private func setupRecognizer() throws {
        guard let speech = SFSpeechRecognizer(locale: Locale(identifier: config.locale)), speech.isAvailable else {
            throw appError("Speech recognizer is unavailable for locale '\(config.locale)'.")
        }
        if !config.allowNetworkSpeech && !speech.supportsOnDeviceRecognition {
            throw appError("On-device speech recognition is unavailable for '\(config.locale)'. Use --locale en-US or pass --allow-network-speech.")
        }
        recognizer = speech
    }

    private func startMicrophone() throws {
        let engine = AVAudioEngine()
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw appError("Microphone returned an invalid format. Check the input device in System Settings → Sound.")
        }
        sampleRate = format.sampleRate
        self.engine = engine

        startTask(primer: [])
        try installMicTap(input, format: format) { [weak self] buffer, _ in
            guard let self, let copy = copyPCMBuffer(buffer) else { return }
            self.queue.async { self.processBuffer(copy) }
        }
        tapInstalled = true
        engine.prepare()
        try engine.start()
        self.note("Listening on microphone (locale \(config.locale))… Press Ctrl+C to stop.")
    }

    private func startAudioFile(_ path: String) throws {
        let url = URL(fileURLWithPath: path).standardizedFileURL
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        guard format.sampleRate > 0 else { throw appError("Audio file has invalid sample rate.") }
        sampleRate = format.sampleRate

        startTask(primer: [])
        self.note("Streaming \(url.lastPathComponent) at realtime pace (no microphone).")
        let stopLock = self.stopLock
        fileFeedQueue.async { [weak self] in
            guard let self else { return }
            while true {
                stopLock.lock()
                let stopped = self.fileFeedStopped
                stopLock.unlock()
                if stopped { return }

                let done: Bool = autoreleasepool {
                    guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 2048),
                          (try? file.read(into: buffer)) != nil, buffer.frameLength > 0 else { return true }
                    self.queue.async { self.processBuffer(buffer) }
                    Thread.sleep(forTimeInterval: Double(buffer.frameLength) / format.sampleRate)
                    return false
                }
                if done {
                    self.queue.async { self.stopAndDrain(reason: "end of audio file") }
                    return
                }
            }
        }
    }

    private func setFileFeedStopped() {
        stopLock.lock()
        fileFeedStopped = true
        stopLock.unlock()
    }

    private func startTask(primer: [(startTime: TimeInterval, buffer: AVAudioPCMBuffer)]) {
        let id = nextTaskID
        nextTaskID += 1
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.requiresOnDeviceRecognition = !config.allowNetworkSpeech
        request.taskHint = .dictation
        if #available(macOS 13.0, *) { request.addsPunctuation = true }

        let task = recognizer.recognitionTask(with: request) { [weak self] result, error in
            self?.queue.async { self?.handleRecognition(taskID: id, result: result, error: error) }
        }
        currentTask = ActiveTask(id: id, request: request, task: task)
        taskCreatedAudioTime[id] = audioClock
        for item in primer { request.append(item.buffer) }
    }

    private func endAudioOnce(_ record: ActiveTask) {
        guard !endedAudio.contains(record.id) else { return }
        endedAudio.insert(record.id)
        record.request.endAudio()
    }

    private func processBuffer(_ buffer: AVAudioPCMBuffer) {
        guard !finished, !isDraining else { return }
        currentTask?.request.append(buffer)
        ring.append((audioClock, buffer))
        let bufferStart = audioClock
        audioClock += Double(buffer.frameLength) / sampleRate
        if let channel = buffer.floatChannelData {
            var peak: Float = 0
            vDSP_maxmgv(channel[0], 1, &peak, vDSP_Length(buffer.frameLength))
            micPeakRMS = max(micPeakRMS, peak)
        }
        if let voiceOffset = lastVoiceEndOffset(in: buffer, threshold: Float(config.vadThreshold)) {
            lastSpeechAudioTime = max(lastSpeechAudioTime, bufferStart + voiceOffset)
        }

        let minRingStart = audioClock - 3.0
        if let firstKeep = ring.firstIndex(where: { $0.startTime + Double($0.buffer.frameLength) / sampleRate >= minRingStart }), firstKeep > 0 {
            ring.removeFirst(firstKeep)
        }
    }

    private func primerBuffers(endingAt now: TimeInterval, duration: TimeInterval = 1.0) -> [(startTime: TimeInterval, buffer: AVAudioPCMBuffer)] {
        ring.filter { $0.startTime + Double($0.buffer.frameLength) / sampleRate > now - duration && $0.startTime < now }
    }

    private func handleRecognition(taskID: Int, result: SFSpeechRecognitionResult?, error: Error?) {
        guard !finished else { return }
        let isCurrent = currentTask?.id == taskID
        guard let record = isCurrent ? currentTask : previousTasks[taskID] else { return }

        if let result {
            // Split formattedString on whitespace so punctuation stays attached to its word and
            // word positions do not shift when ASR changes segment grouping between partials.
            let words = result.bestTranscription.formattedString.split(whereSeparator: { $0.isWhitespace }).map(String.init)
            let textBefore = window.activeText()
            window.ingest(taskID: taskID, rawWords: words, isFinal: result.isFinal, referenceTime: audioClock)
            if window.activeText() != textBefore { lastWindowChangeAt = Date() }
            if config.verbose {
                self.note(String(format: "  [asr t=%.2f task=%d final=%d words=%d] tail=[%@] window=[%@]",
                                   audioClock, taskID, result.isFinal ? 1 : 0, words.count,
                                   words.suffix(8).joined(separator: " "), String(window.activeText().suffix(120))))
            }
            if !words.isEmpty { consecutiveEarlyFailures = 0 }
        }
        if let error {
            self.note("  [speech error task=\(taskID)] \(error.localizedDescription)")
        }

        guard result?.isFinal == true || error != nil else { return }
        window.markTaskFinished(taskID, referenceTime: audioClock)

        if isCurrent {
            currentTask = nil
            if !isDraining {
                let createdAt = taskCreatedAudioTime[taskID] ?? 0
                if error != nil {
                    // On-device tasks can end on long silence or OS timeouts; restart seamlessly.
                    if audioClock - createdAt < 3 { consecutiveEarlyFailures += 1 } else { consecutiveEarlyFailures = 0 }
                    if consecutiveEarlyFailures >= 6 {
                        stopAndDrain(reason: "speech recognizer repeatedly failed: \(error!.localizedDescription)")
                        return
                    }
                }
                startTask(primer: primerBuffers(endingAt: audioClock))
                if error == nil { self.note("↻ Restarted speech task on utterance end.") }
            }
        } else {
            previousTasks.removeValue(forKey: taskID)
            record.task.cancel() // Ensure Speech releases the finished task's resources.
        }
    }

    private func rotateSpeechTaskIfNeeded() {
        guard let current = currentTask, let createdAt = taskCreatedAudioTime[current.id],
              audioClock - createdAt >= config.taskSeconds else { return }
        var retiring = current
        retiring.drainDeadline = Date().addingTimeInterval(4)
        previousTasks[retiring.id] = retiring
        currentTask = nil
        endAudioOnce(retiring)
        startTask(primer: primerBuffers(endingAt: audioClock))
        self.note("↻ Rotated speech task at \(Int(audioClock))s (rolling context preserved).")
    }

    private func tick() {
        guard !finished else { return }

        let nowWall = Date()
        for (id, task) in previousTasks where task.drainDeadline.map({ nowWall >= $0 }) ?? false {
            window.markTaskFinished(id, referenceTime: audioClock)
            task.task.cancel()
            previousTasks.removeValue(forKey: id)
            endedAudio.remove(id)
        }

        if isDraining {
            let elapsed = nowWall.timeIntervalSince(drainStartedAt)
            if elapsed >= 2.5 || (elapsed >= 0.5 && nowWall.timeIntervalSince(lastWindowChangeAt) > 1.0) {
                finishDrain()
            }
            return
        }

        if !warnedSilentMic, config.audioFile == nil, audioClock >= 4, micPeakRMS < 0.0005 {
            warnedSilentMic = true
            self.note("⚠ Microphone signal is silent/zero after 4s. Check System Settings → Sound → Input (input volume, correct mic) and Privacy & Security → Microphone.")
        }
        if config.verbose, audioClock - lastVerboseLevelLog >= 2 {
            lastVerboseLevelLog = audioClock
            self.note(String(format: "  [mic t=%.1fs peakRMS=%.4f windowWords=%d]", audioClock, micPeakRMS, window.activeText().split(separator: " ").count))
        }

        if config.duration > 0, nowWall.timeIntervalSince(startedAt) >= config.duration {
            stopAndDrain(reason: "duration limit reached")
            return
        }

        rotateSpeechTaskIfNeeded()
        window.prune(referenceTime: audioClock)

        if !commitInFlight, !previewInFlight {
            let silence = audioClock - lastSpeechAudioTime
            let stableFor = nowWall.timeIntervalSince(lastWindowChangeAt)
            if let chunk = window.nextChunk(now: audioClock, silenceDuration: silence, textStableDuration: stableFor,
                                            maxChunkSeconds: config.maxChunkSeconds, maxChunkTokens: simplifier.chunkTokenBudget) {
                commitOrDiscard(chunk)
                return
            }
        }

        if !commitInFlight, !previewInFlight, stderrIsTTY, audioClock - lastRefreshAt >= config.refreshSeconds {
            let text = window.activeText()
            if !text.isEmpty, text != lastPreviewInput {
                lastPreviewInput = text
                lastRefreshAt = audioClock
                previewInFlight = true
                let epoch = commitEpoch
                inferenceQueue.async { [weak self] in
                    guard let self else { return }
                    let simplified = try? self.simplifier.simplify(text)
                    self.queue.async {
                        self.previewInFlight = false
                        // Show latest completed preview as long as no new chunk was committed meanwhile;
                        // requiring window text to be identical dropped previews during continuous speech.
                        guard !self.isDraining, !self.finished, self.commitEpoch == epoch,
                              let simplified, !simplified.isEmpty else { return }
                        self.showLivePreview(simplified)
                    }
                }
            }
        }
    }

    private func launchCommit(_ chunk: SpeechChunk) {
        commitInFlight = true
        if config.verbose {
            self.note(String(format: "  [commit t=%.2f] %@", audioClock, chunk.text))
        }
        clearLivePreview()
        inferenceQueue.async { [weak self] in
            guard let self else { return }
            var simplified: String? = nil
            var errorMessage: String? = nil
            do {
                simplified = try self.simplifier.simplify(chunk.text)
            } catch {
                errorMessage = error.localizedDescription
            }
            self.queue.async {
                self.finishCommit(chunk: chunk, simplified: simplified, errorMessage: errorMessage)
            }
        }
    }

    private func finishCommit(chunk: SpeechChunk, simplified: String?, errorMessage: String?) {
        clearLivePreview()
        window.commit(chunk)
        commitEpoch += 1
        commitInFlight = false
        lastPreviewInput = ""
        lastRefreshAt = -100

        let rawWordCount = chunk.text.split(whereSeparator: { $0.isWhitespace }).count
        let tinyUnpunctuated = rawWordCount < 3 && !chunk.text.contains(where: { ".?!".contains($0) })
        let text = tinyUnpunctuated ? chunk.text : (simplified.flatMap { $0.isEmpty ? nil : $0 } ?? chunk.text)
        if let errorMessage {
            self.note("warning: simplification failed (\(errorMessage)); printed raw transcript for this chunk.")
        }
        printCommitted(text, original: chunk.text)

        if isDraining { finishDrain() }
    }

    private func printCommitted(_ text: String, original: String) {
        guard !text.isEmpty else { return }
        committedChunks += 1
        let output: String
        if config.showOriginal {
            output = stdoutIsTTY ? "\(text)\n\u{1B}[2m  original: \(original)\u{1B}[0m" : "\(text)\n  original: \(original)"
        } else {
            output = text
        }
        FileHandle.standardOutput.write(Data((output + "\n").utf8))
        fflush(stdout)
    }

    private func showLivePreview(_ text: String) {
        guard stderrIsTTY else { return }
        let maxCols = terminalColumns(fd: STDERR_FILENO) - 8
        let visible = truncateToColumns(text, columns: max(20, maxCols))
        FileHandle.standardError.write(Data(("\r\u{1B}[2K\u{1B}[36mlive ›\u{1B}[0m " + visible).utf8))
        liveLineVisible = true
    }

    private func clearLivePreview() {
        guard liveLineVisible else { return }
        FileHandle.standardError.write(Data("\r\u{1B}[2K".utf8))
        liveLineVisible = false
    }

    private func installSignals() {
        for sig in [SIGINT, SIGTERM] {
            signal(sig, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: sig, queue: queue)
            source.setEventHandler { [weak self] in
                guard let self else { return }
                self.interruptCount += 1
                if self.interruptCount >= 2 {
                    self.cleanup()
                    exit(130)
                }
                self.stopAndDrain(reason: "interrupt received")
            }
            source.resume()
            signalSources.append(source)
        }
    }

    private func stopAndDrain(reason: String) {
        guard !isDraining, !finished else { return }
        isDraining = true
        drainStartedAt = Date()
        lastWindowChangeAt = Date()
        clearLivePreview()
        self.note("Stopping (\(reason)); finishing remaining speech…")

        setFileFeedStopped()
        if tapInstalled, let engine {
            engine.inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }
        engine?.stop()
        if let current = currentTask { endAudioOnce(current) }
        for task in previousTasks.values { endAudioOnce(task) }
    }

    private func finishDrain() {
        guard isDraining, !finished, !commitInFlight else { return }
        if let chunk = window.drainRemaining() {
            if chunk.text.rangeOfCharacter(from: .alphanumerics) == nil {
                window.commit(chunk)
                finishDrain()
                return
            }
            launchCommit(chunk)
            return
        }
        completeExit()
    }

    /// Feeds real speech chunks to T5; consumes stray punctuation-only fragments (like ".") silently.
    private func commitOrDiscard(_ chunk: SpeechChunk) {
        if chunk.text.rangeOfCharacter(from: .alphanumerics) == nil {
            window.commit(chunk)
            return
        }
        launchCommit(chunk)
    }

    private func completeExit() {
        guard !finished else { return }
        finished = true
        timer?.cancel()
        timer = nil
        cleanup()
        self.note(String(format: "Done. %d simplified chunk%@ from %.1fs of audio.", committedChunks, committedChunks == 1 ? "" : "s", audioClock))
        exit(0)
    }

    private func cleanup() {
        if tapInstalled, let engine {
            engine.inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }
        engine?.stop()
        setFileFeedStopped()
        for task in previousTasks.values { task.task.cancel() }
        currentTask?.task.cancel()
        if let simplifier { inferenceQueue.sync { simplifier.close() } }
    }
}

// MARK: - Self-tests

private struct TestFailure: Error, CustomStringConvertible {
    let description: String
}

private func expect(_ condition: Bool, _ message: String) throws {
    if !condition { throw TestFailure(description: message) }
}

private func requireValue<T>(_ value: T?, _ message: String) throws -> T {
    guard let value else { throw TestFailure(description: message) }
    return value
}

func runSelfTests(config: Config) throws {
    try expect(joinWords(["hello", ",", "world", "."]) == "hello, world.", "punctuation spacing failed")
    try expect(joinWords(["we", "'re", "(", "ready", ")"]) == "we're (ready)", "contraction joining failed")
    try expect(isSentenceEnding("cells.") && !isSentenceEnding(".com") && !isSentenceEnding("example.com"), "sentence-ending check failed")

    // VAD sub-window timing: loud first half + silent second half reports exact voice end, pure silence returns nil.
    do {
        let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!
        let half = 1600 // 0.1s at 16 kHz
        let loudBuf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(half * 2))!
        loudBuf.frameLength = AVAudioFrameCount(half * 2)
        let ptr = loudBuf.floatChannelData![0]
        for i in 0..<(half * 2) { ptr[i] = i < half ? 0.2 : 0.0 }
        let offset = lastVoiceEndOffset(in: loudBuf, threshold: 0.012)
        try expect(offset != nil && abs(offset! - 0.1) < 0.051, "VAD voice end offset wrong: \(String(describing: offset))")
        let silentBuf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(half))!
        silentBuf.frameLength = AVAudioFrameCount(half)
        memset(silentBuf.floatChannelData![0], 0, half * MemoryLayout<Float>.size)
        try expect(lastVoiceEndOffset(in: silentBuf, threshold: 0.012) == nil, "pure silence buffer must return nil")

        // Microphone tap buffers must copy their actual PCM samples, not zero-length byte ranges.
        let copied = try requireValue(copyPCMBuffer(loudBuf), "copyPCMBuffer returned nil")
        try expect(copied.frameLength == loudBuf.frameLength, "copied frameLength mismatch")
        try expect(copied.floatChannelData![0][10] == 0.2 && copied.floatChannelData![0][half + 10] == 0,
                   "copyPCMBuffer did not copy PCM samples accurately")
    }

    // 1. Pause commits whole phrase, advances commit state, and late partials never resurrect words.
    do {
        let window = RollingTranscriptWindow(windowSeconds: 20, maxWindowTokens: 200, pauseSeconds: 0.6, tokenCounter: estimateTokens)
        window.ingest(taskID: 1, rawWords: ["the", "assay", "measured", "severe", "fatigue"], isFinal: false, referenceTime: 1)
        try expect(window.nextChunk(now: 1.2, silenceDuration: 0.1, textStableDuration: 1.0, maxChunkSeconds: 10, maxChunkTokens: 80) == nil,
                   "volatile phrase should not commit during continuous speech")
        try expect(window.nextChunk(now: 1.5, silenceDuration: 0.6, textStableDuration: 0.05, maxChunkSeconds: 10, maxChunkTokens: 80) == nil,
                   "pause must wait while ASR is still transcribing pre-pause speech")
        let chunk = window.nextChunk(now: 2.0, silenceDuration: 0.7, textStableDuration: 0.7, maxChunkSeconds: 10, maxChunkTokens: 80)
        try expect(chunk?.text == "the assay measured severe fatigue", "pause should commit full phrase, got \(String(describing: chunk?.text))")
        window.commit(chunk!)
        try expect(window.isEmpty, "committed words should leave the uncommitted window")
        window.ingest(taskID: 1, rawWords: ["the", "assay", "measured", "severe", "fatigue", "today"], isFinal: false, referenceTime: 2.2)
        try expect(window.activeText() == "today", "late partial resurrected committed words: \(window.activeText())")
    }

    // 2. Rolling window time horizon and token budget bound context without losing future words.
    do {
        let window = RollingTranscriptWindow(windowSeconds: 10, maxWindowTokens: 8, pauseSeconds: 0.6, tokenCounter: estimateTokens)
        let words = (0..<20).map { "word\($0)" }
        // Two identical partials plus 0.4s elapsed -> confirmed prefix.
        window.ingest(taskID: 1, rawWords: words, isFinal: false, referenceTime: 19)
        window.ingest(taskID: 1, rawWords: words, isFinal: false, referenceTime: 20)
        try expect(estimateTokens(window.activeText()) <= 8, "token budget exceeded")
        // Evicted words must not come back even though task 1 is still active.
        window.ingest(taskID: 1, rawWords: words + ["new"], isFinal: false, referenceTime: 20.2)
        try expect(!window.activeText().contains("word0"), "token-evicted words returned")
        try expect(window.activeText().hasSuffix("new"), "new word missing after token eviction")

        let ageWindow = RollingTranscriptWindow(windowSeconds: 10, maxWindowTokens: 500, pauseSeconds: 0.6, tokenCounter: estimateTokens)
        for i in 0..<30 {
            ageWindow.ingest(taskID: 1, rawWords: Array(0...i).map { "w\($0)" }, isFinal: false, referenceTime: Double(i))
        }
        try expect(!ageWindow.activeText().contains("w0 "), "age-pruned word w0 still present: \(ageWindow.activeText())")
        try expect(ageWindow.activeText().contains("w29"), "recent word w29 missing")
    }

    // 3. ASR partial revisions update only the volatile tail, never already-committed words.
    do {
        let window = RollingTranscriptWindow(windowSeconds: 20, maxWindowTokens: 200, pauseSeconds: 0.6, tokenCounter: estimateTokens)
        window.ingest(taskID: 1, rawWords: ["a", "spectrophotometric", "assy"], isFinal: false, referenceTime: 1.0)
        window.ingest(taskID: 1, rawWords: ["a", "spectrophotometric", "assay"], isFinal: false, referenceTime: 1.2)
        // "a", "spectrophotometric" survived revision (common prefix = 2), "assay" just changed.
        window.markTaskFinished(1, referenceTime: 1.3)
        let finalChunk = window.nextChunk(now: 2.5, silenceDuration: 1.2, textStableDuration: 1, maxChunkSeconds: 5, maxChunkTokens: 80)
        try expect(finalChunk?.text == "a spectrophotometric assay", "finished task final text wrong: \(String(describing: finalChunk?.text))")
    }

    // 4. Task rotation: primer overlap deduplicated against committed tail and active task junction.
    do {
        let window = RollingTranscriptWindow(windowSeconds: 20, maxWindowTokens: 200, pauseSeconds: 0.6, tokenCounter: estimateTokens)
        window.ingest(taskID: 1, rawWords: ["nitric", "oxide"], isFinal: false, referenceTime: 1)
        window.markTaskFinished(1, referenceTime: 1.5)
        let c = window.nextChunk(now: 2, silenceDuration: 1, textStableDuration: 1, maxChunkSeconds: 10, maxChunkTokens: 80)!
        window.commit(c)

        // New task 2's primer re-heard "nitric oxide" (already committed); only "synthase" is new.
        window.ingest(taskID: 2, rawWords: ["nitric", "oxide", "synthase"], isFinal: false, referenceTime: 2.1)
        try expect(window.activeText() == "synthase", "primerSkip failed: \(window.activeText())")
    }
    do {
        // Uncommitted overlap: old task ends with words that also start new task's primer.
        let window = RollingTranscriptWindow(windowSeconds: 20, maxWindowTokens: 200, pauseSeconds: 0.6, tokenCounter: estimateTokens)
        window.ingest(taskID: 1, rawWords: ["the", "nitric", "oxide"], isFinal: false, referenceTime: 1)
        window.ingest(taskID: 2, rawWords: ["nitric", "oxide", "synthase"], isFinal: false, referenceTime: 1.2)
        try expect(window.activeText() == "the nitric oxide synthase", "junction dedup failed: \(window.activeText())")

        // Late final from task 1 tries to re-add its tail words -> must stay deduplicated.
        window.markTaskFinished(1, referenceTime: 1.4)
        window.ingest(taskID: 2, rawWords: ["nitric", "oxide", "synthase", "activity"], isFinal: false, referenceTime: 1.6)
        try expect(window.activeText() == "the nitric oxide synthase activity", "late task-1 overlap broke stitch: \(window.activeText())")
    }

    // 5b. Thinking pauses mid-sentence ("Deferred", "in an") do not shred one sentence into 1-word chunks.
    do {
        let window = RollingTranscriptWindow(windowSeconds: 20, maxWindowTokens: 200, pauseSeconds: 0.5, tokenCounter: estimateTokens)
        window.ingest(taskID: 1, rawWords: ["Deferred"], isFinal: false, referenceTime: 1.0)
        try expect(window.nextChunk(now: 1.6, silenceDuration: 0.6, textStableDuration: 0.5, maxChunkSeconds: 10, maxChunkTokens: 80) == nil,
                   "1-word fragment must not commit on a short pause")

        window.ingest(taskID: 1, rawWords: ["Deferred", "interrupt", "handling"], isFinal: false, referenceTime: 1.7)
        try expect(window.nextChunk(now: 2.4, silenceDuration: 0.6, textStableDuration: 0.5, maxChunkSeconds: 10, maxChunkTokens: 80) == nil,
                   "3-word fragment must not commit on a short pause")

        // Speaker continues: dangling "in an" should never be committed as a standalone fragment either.
        window.ingest(taskID: 1, rawWords: ["Deferred", "interrupt", "handling", "in", "an"], isFinal: false, referenceTime: 2.5)
        let dangling = window.nextChunk(now: 3.2, silenceDuration: 0.6, textStableDuration: 0.5, maxChunkSeconds: 10, maxChunkTokens: 80)
        try expect(dangling == nil || !dangling!.text.hasSuffix("in") && !dangling!.text.contains("in an"),
                   "dangling 'in an' should be held back: \(String(describing: dangling?.text))")

        let full = ["Deferred", "interrupt", "handling", "in", "an", "ISR", "task", "keeps", "routines", "deterministic"]
        window.ingest(taskID: 1, rawWords: full, isFinal: false, referenceTime: 3.3)
        let committed = window.nextChunk(now: 4.0, silenceDuration: 0.6, textStableDuration: 0.5, maxChunkSeconds: 10, maxChunkTokens: 80)
        try expect(committed?.text == full.joined(separator: " "), "full sentence should commit together, got \(String(describing: committed?.text))")
    }

    // Long silence still commits a genuine short utterance, while a cap split absorbs 1-word orphans.
    do {
        let window = RollingTranscriptWindow(windowSeconds: 20, maxWindowTokens: 200, pauseSeconds: 0.5, tokenCounter: estimateTokens)
        window.ingest(taskID: 1, rawWords: ["stop", "now"], isFinal: false, referenceTime: 1)
        let shortChunk = window.nextChunk(now: 3, silenceDuration: 1.8, textStableDuration: 1.5, maxChunkSeconds: 10, maxChunkTokens: 80)
        try expect(shortChunk?.text == "stop now", "genuine short phrase after long silence should commit")

        let capWindow = RollingTranscriptWindow(windowSeconds: 20, maxWindowTokens: 200, pauseSeconds: 5, tokenCounter: estimateTokens)
        let words = (0..<14).map { "w\($0)" }
        capWindow.ingest(taskID: 1, rawWords: words, isFinal: false, referenceTime: 0)
        capWindow.markTaskFinished(1, referenceTime: 0.2)
        let capped = capWindow.nextChunk(now: 12, silenceDuration: 0.1, textStableDuration: 0, maxChunkSeconds: 10, maxChunkTokens: 80)
        if let capped { capWindow.commit(capped) }
        try expect(capWindow.isEmpty, "cap split stranded a tiny orphan tail: \(capWindow.activeText())")
    }

    // 5c. At a size cap, split near a clause boundary inside the allowed span, not on an early comma.
    do {
        let window = RollingTranscriptWindow(windowSeconds: 20, maxWindowTokens: 200, pauseSeconds: 0.6, tokenCounter: estimateTokens)
        let words = ["The", "spectral,", "photometric", "assay", "measured", "nitric", "oxide", "levels",
                     "in", "cells,", "and", "the", "results", "showed", "a", "clear", "increase"]
        window.ingest(taskID: 1, rawWords: words, isFinal: true, referenceTime: 0)
        let chunk = window.nextChunk(now: 12, silenceDuration: 0.1, textStableDuration: 1, maxChunkSeconds: 10, maxChunkTokens: 80)
        try expect(chunk != nil && chunk!.text != "The spectral,", "cap split picked tiny early comma: \(String(describing: chunk?.text))")
    }

    // 5d. ASR re-tokenizing earlier punctuation or inserting words never resurrects or drops words at the frontier.
    do {
        let window = RollingTranscriptWindow(windowSeconds: 20, maxWindowTokens: 200, pauseSeconds: 0.5, tokenCounter: estimateTokens)
        let h1 = ["The", "spectral", "assay", "quantified", "nitric", "oxide", "in", "cells"]
        window.ingest(taskID: 1, rawWords: h1, isFinal: false, referenceTime: 1)
        let chunk = window.nextChunk(now: 2, silenceDuration: 1.5, textStableDuration: 1, maxChunkSeconds: 10, maxChunkTokens: 80)!
        window.commit(chunk)
        // ASR merges/re-attaches punctuation and adds new words "we observed":
        // array length can even shrink or shift, yet only new words must appear.
        let h2 = ["The", "spectral,", "assay", "quantified", "nitric oxide", "in", "cells", "we"]
        window.ingest(taskID: 1, rawWords: h2, isFinal: false, referenceTime: 1.6)
        try expect(!window.activeText().contains("assay"), "committed prefix resurrected after re-tokenization: \(window.activeText())")

        let window2 = RollingTranscriptWindow(windowSeconds: 20, maxWindowTokens: 200, pauseSeconds: 0.5, tokenCounter: estimateTokens)
        window2.ingest(taskID: 1, rawWords: h1, isFinal: false, referenceTime: 1)
        let c = window2.nextChunk(now: 2, silenceDuration: 1.5, textStableDuration: 1, maxChunkSeconds: 10, maxChunkTokens: 80)!
        window2.commit(c)
        let h3 = ["The", "spectral", "assay", "quantified", "nitric", "oxide", "in", "cells", "we", "observed"]
        window2.ingest(taskID: 1, rawWords: h3, isFinal: false, referenceTime: 1.6)
        try expect(window2.activeText() == "we observed", "expected new tail 'we observed', got '\(window2.activeText())'")
        let h4 = ["The", "spectral", "assay", "quantified", "nitric", "oxide", "in", "cells", "we", "observed", "that"]
        window2.ingest(taskID: 1, rawWords: h4, isFinal: false, referenceTime: 1.8)
        try expect(window2.activeText() == "we observed that", "expected growing tail 'we observed that', got '\(window2.activeText())'")
    }

    // 5e. End-to-end simulated speaker pausing mid-sentence -> one cohesive chunk, not 1-word shards.
    do {
        let window = RollingTranscriptWindow(windowSeconds: 20, maxWindowTokens: 200, pauseSeconds: 0.5, tokenCounter: estimateTokens)
        let sentence = ["Deferred", "interrupt", "handling", "in", "an", "ISR", "task", "keeps", "routines", "deterministic",
                        "by", "pushing", "heavy", "work", "out", "of", "hardware", "context", "into", "schedules"]
        // Word availability timeline with ~0.7s thinking pauses after words 1, 3, and 5.
        let arrivalTime: [TimeInterval] = [0.5, 1.2, 1.45, 2.2, 2.4, 3.1, 3.35, 3.6, 3.85, 4.1, 4.35, 4.6, 4.85, 5.1, 5.35, 5.6, 5.85, 6.1, 6.35, 6.6]
        var emittedChunks: [String] = []
        var lastSeenJoined = ""
        var lastChange: TimeInterval = 0
        var now: TimeInterval = 0
        while now <= 9.0 {
            let count = arrivalTime.filter { $0 <= now }.count
            let words = Array(sentence.prefix(count))
            let joined = words.joined(separator: " ")
            if joined != lastSeenJoined { lastSeenJoined = joined; lastChange = now }
            if count > 0 { window.ingest(taskID: 1, rawWords: words, isFinal: false, referenceTime: now) }
            let lastSpeech = arrivalTime.filter { $0 <= now }.last ?? 0
            let silence = now - lastSpeech
            if let chunk = window.nextChunk(now: now, silenceDuration: silence, textStableDuration: now - lastChange,
                                            maxChunkSeconds: 10, maxChunkTokens: 80) {
                window.commit(chunk)
                emittedChunks.append(chunk.text)
            }
            now += 0.1
        }
        try expect(emittedChunks.count == 1, "expected one cohesive sentence chunk, got \(emittedChunks.count): \(emittedChunks)")
        try expect(emittedChunks.first?.contains("schedules") == true && emittedChunks.first?.hasPrefix("Deferred") == true,
                   "committed sentence incomplete: \(emittedChunks)")
    }

    // 6. Core ML + SentencePiece end-to-end check when export exists.
    let root = URL(fileURLWithPath: config.modelDir)
    if FileManager.default.fileExists(atPath: root.appendingPathComponent("generation.json").path) {
        print("Self-test: checking Core ML + SentencePiece simplifier…")
        let started = Date()
        let simplifier = try Simplifier(modelDir: config.modelDir, computeUnits: config.computeUnits)
        print(String(format: "  Models loaded in %.3fs", Date().timeIntervalSince(started)))
        let t0 = Date()
        let first = try simplifier.simplify("The spectrophotometric assay quantified nitric oxide synthase activity.")
        let firstMs = Date().timeIntervalSince(t0) * 1000
        let t1 = Date()
        let second = try simplifier.simplify("The participants exhibited increased fatigue.")
        let secondMs = Date().timeIntervalSince(t1) * 1000
        simplifier.close()
        print("  OUT 1 (\(Int(firstMs)) ms): \(first)")
        print("  OUT 2 (\(Int(secondMs)) ms): \(second)")
        try expect(!first.isEmpty && !second.isEmpty, "model produced empty output")
    }

    print("PASS: all self-tests passed.")
}

// MARK: - Entry point

let config = parseConfig(Array(CommandLine.arguments.dropFirst()))
if config.help {
    print(usageText)
    exit(0)
}
if config.selfTest {
    do {
        try runSelfTests(config: config)
        exit(0)
    } catch {
        fail("Self-test failed: \(error)")
    }
}

// Global static storage retains the session for the entire lifetime of the process.
var retainedSession: LiveSession?
if !bootstrapIfNeeded(config: config) {
    retainedSession = LiveSession(config: config)
    retainedSession?.run()
}
