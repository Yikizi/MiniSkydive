// Protocol: a request is a little-endian UInt32 byte count and that many bytes of 16 kHz mono PCM16.
// The answer is one JSON line: {"text": ..., "ms": ...} or {"error": ...}. {"ready": true} comes first.
// The process ends when stdin closes, so it never outlives the brain.
import FluidAudio
import Foundation

func emit(_ obj: [String: Any]) {
    guard var data = try? JSONSerialization.data(withJSONObject: obj) else { return }
    data.append(0x0A)
    FileHandle.standardOutput.write(data)
}

func readExactly(_ count: Int) -> Data? {
    var out = Data()
    while out.count < count {
        guard let part = try? FileHandle.standardInput.read(upToCount: count - out.count), !part.isEmpty else { return nil }
        out.append(part)
    }
    return out
}

let dir = CommandLine.arguments.count > 1 ? URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true) : nil
do {
    let models = try AsrModels.loadLocal(from: dir ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/FluidAudio/Models/parakeet-tdt-0.6b-v3"), version: .v3)
    let asr = AsrManager(config: .default)
    try await asr.loadModels(models)
    let layers = await asr.decoderLayerCount
    var warm = try TdtDecoderState(decoderLayers: layers)
    _ = try? await asr.transcribe([Float](repeating: 0, count: 16_000), decoderState: &warm)
    emit(["ready": true])

    while let head = readExactly(4) {
        let count = head.enumerated().reduce(0) { $0 + Int($1.element) << (8 * $1.offset) }
        guard count <= 16_000 * 2 * 600, let pcm = readExactly(count) else { break }
        let start = Date()
        var samples = [Float](repeating: 0, count: count / 2)
        pcm.withUnsafeBytes { raw in
            for i in samples.indices {
                samples[i] = Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: i * 2, as: Int16.self))) / 32768
            }
        }
        // The language only fixes the script to Latin (no stray Cyrillic); every Latin-script language still works.
        // Parakeet needs a little context after the last word and rejects clips under one second.
        samples += [Float](repeating: 0, count: max(3_200, 16_000 - samples.count))
        do {
            var state = try TdtDecoderState(decoderLayers: layers)
            let result = try await asr.transcribe(samples, decoderState: &state, language: .estonian)
            emit(["text": result.text, "ms": Date().timeIntervalSince(start) * 1000])
        } catch {
            emit(["error": "\(error.localizedDescription)"])
        }
    }
} catch {
    emit(["error": "\(error.localizedDescription)"])
    exit(1)
}
