#!/usr/bin/env swift
import Accelerate
import CoreML
import Foundation

struct Settings: Decodable {
    let prefix: String
    let source_length, target_length, start_id, eos_id, pad_id: Int
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

let args = CommandLine.arguments
guard (2...3).contains(args.count) else {
    fail("Usage: swift scripts/simplify.swift \"Text to simplify\" [artifacts/coreml]")
}
let root = URL(fileURLWithPath: args.count == 3 ? args[2] : "artifacts/coreml")

// Use the exported SentencePiece vocabulary for both directions.
func sentencePiece(_ tool: String, _ format: String, _ line: String) throws -> String {
    let process = Process(), input = Pipe(), output = Pipe()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = [tool, "--model=" + root.appendingPathComponent("tokenizer/spiece.model").path, format]
    process.standardInput = input
    process.standardOutput = output
    try process.run()
    input.fileHandleForWriting.write(Data((line + "\n").utf8))
    input.fileHandleForWriting.closeFile()
    let data = output.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    guard process.terminationStatus == 0 else { fail("\(tool) failed. Check the model path and brew install sentencepiece.") }
    return String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
}

func load(_ name: String) throws -> MLModel {
    let url = try MLModel.compileModel(at: root.appendingPathComponent(name + ".mlpackage"))
    defer { try? FileManager.default.removeItem(at: url) }
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndNeuralEngine
    return try MLModel(contentsOf: url, configuration: config)
}

func integers(_ values: [Int], vector: Bool = false) throws -> MLMultiArray {
    let n = NSNumber(value: values.count)
    let array = try MLMultiArray(shape: vector ? [n] : [1, n], dataType: .int32)
    for (i, value) in values.enumerated() { array[i] = NSNumber(value: value) }
    return array
}

func predict(_ model: MLModel, _ inputs: [String: MLMultiArray], _ key: String) throws -> MLMultiArray {
    let features = try MLDictionaryFeatureProvider(dictionary: inputs)
    let result = try model.prediction(from: features)
    guard let array = result.featureValue(for: key)?.multiArrayValue else { fail("Missing \(key)") }
    return array
}

func simplify(_ text: String) throws -> String {
    let config = try Data(contentsOf: root.appendingPathComponent("generation.json"))
    let c = try JSONDecoder().decode(Settings.self, from: config)
    let line = text.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    let encoded = try sentencePiece("spm_encode", "--output_format=id", c.prefix + line)
    let pieces = encoded.split(separator: " ").compactMap { Int($0) }
    var ids = Array(pieces.prefix(c.source_length - 1))
    ids.append(c.eos_id)
    let padding = c.source_length - ids.count
    let mask = try integers(Array(repeating: 1, count: ids.count) + Array(repeating: 0, count: padding))
    let source = try integers(ids + Array(repeating: c.pad_id, count: padding))
    let encoder = try load("Encoder"), decoder = try load("Decoder")
    let hidden = try predict(encoder, ["input_ids": source, "attention_mask": mask], "hidden_states")
    let tokens = try integers(Array(repeating: c.pad_id, count: c.target_length))
    tokens[0] = NSNumber(value: c.start_id)
    var output = [String]()
    for i in 0..<c.target_length {
        let logits = try predict(decoder, [
            "decoder_ids": tokens, "hidden_states": hidden, "attention_mask": mask,
            "position": try integers([i], vector: true)
        ], "logits")
        // T5-small has 32,000 SentencePiece tokens and 100 extra sentinel IDs.
        let next = Int(logits.withUnsafeBufferPointer(ofType: Float.self) { scores in
            vDSP.indexOfMaximum(scores.prefix(32100)).0
        })
        guard logits[next].floatValue.isFinite else { fail("Invalid decoder logits") }
        if next == c.eos_id { break }
        if (3..<32000).contains(next) { output.append(String(next)) }
        if i + 1 < c.target_length { tokens[i + 1] = NSNumber(value: next) }
    }
    return try sentencePiece("spm_decode", "--input_format=id", output.joined(separator: " "))
}

do { print(try simplify(args[1])) }
catch { fail(error.localizedDescription) }
