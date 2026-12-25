import AVFoundation
import AppKit
import CoreMedia
import CoreVideo
import Foundation
import ScreenCaptureKit

/// The last minutes of the screen as video, so that the planner can look back. Files of about ten seconds, named by the
/// time of their first picture in milliseconds; `script_lib/replay.py` reads them. A picture is only stored when the
/// screen changes. Nothing leaves the Mac by itself, and what is too old is deleted.
public final class ScreenRecorder: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    private static let segmentSeconds = 10.0
    private static let spareBytes: Int64 = 3_000_000_000

    private let queue = DispatchQueue(label: "ai.miniskydive.recorder", qos: .utility)
    // Everything below only on `queue`.
    private var folder: URL?
    private var keepSeconds = 1800.0
    private var maxEdge = 1280
    private var stream: SCStream?
    private var opening = false
    private var timer: DispatchSourceTimer?
    private var watcher: DispatchSourceFileSystemObject?
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var started = 0.0
    private var lastTime = 0.0
    private var lastPixels: CVPixelBuffer?
    private var finishing = 0
    private var retryAt = 0.0

    public func start(folder path: String, minutes: Double, maxEdge: Int) {
        queue.async { [self] in
            end()
            guard minutes > 0 else { return }
            let url = URL(fileURLWithPath: path, isDirectory: true)
            do {
                try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            } catch {
                NSLog("MiniSkydive recorder: %@", error.localizedDescription)
                return
            }
            folder = url
            keepSeconds = minutes * 60
            self.maxEdge = maxEdge
            for f in files(ending: "part") { try? FileManager.default.removeItem(at: f) }
            watch(url)
            let t = DispatchSource.makeTimerSource(queue: queue)
            t.schedule(deadline: .now(), repeating: 1.0, leeway: .milliseconds(200))
            t.setEventHandler { [weak self] in self?.tick() }
            t.resume()
            timer = t
        }
    }

    /// Stop; with `forget`, also delete what there is.
    public func stop(forget: Bool = false) {
        queue.async { [self] in
            let old = folder
            end()
            if forget, let old { try? FileManager.default.removeItem(at: old) }
        }
    }

    /// Stop and wait until the last file is complete. For quitting.
    public func stopAndWait() {
        queue.sync { end() }
        let until = Date().addingTimeInterval(1.0)
        while Date() < until, queue.sync(execute: { finishing > 0 }) { usleep(10_000) }
    }

    private func end() {
        timer?.cancel()
        timer = nil
        watcher?.cancel()
        watcher = nil
        let old = stream
        stream = nil
        if let old { Task { try? await old.stopCapture() } }
        finishSegment()
        lastPixels = nil
        folder = nil
    }

    private func files(ending ext: String) -> [URL] {
        guard let folder else { return [] }
        let all = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        return all.filter { $0.pathExtension == ext }
    }

    /// A reader that wants the newest seconds creates the file `flush`; it is removed once they are readable.
    private func watch(_ url: URL) {
        let fd = open(url.path, O_EVTONLY)
        guard fd >= 0 else { return }
        let w = DispatchSource.makeFileSystemObjectSource(fileDescriptor: fd, eventMask: .write, queue: queue)
        w.setEventHandler { [weak self] in self?.answerFlush() }
        w.setCancelHandler { close(fd) }
        w.resume()
        watcher = w
    }

    private var flushFile: URL? { folder?.appendingPathComponent("flush") }

    private func answerFlush() {
        guard let f = flushFile, FileManager.default.fileExists(atPath: f.path) else { return }
        if writer != nil {
            repeatLast()
            finishSegment()
        } else if finishing == 0 {
            try? FileManager.default.removeItem(at: f)
        }
    }

    private func tick() {
        guard let folder else { return }
        let now = Date().timeIntervalSince1970
        if stream == nil, !opening, now >= retryAt { openStream() }
        if stream != nil, now - lastTime > 0.9 { repeatLast() }  // so that a still screen has pictures too
        let oldest = Int((now - keepSeconds) * 1000)
        var kept = files(ending: "mp4").sorted { $0.lastPathComponent < $1.lastPathComponent }
        while let first = kept.first, (Int(first.deletingPathExtension().lastPathComponent) ?? 0) < oldest {
            try? FileManager.default.removeItem(at: first)
            kept.removeFirst()
        }
        let room = (try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?.volumeAvailableCapacityForImportantUsage
        if let room, room < Self.spareBytes, let first = kept.first { try? FileManager.default.removeItem(at: first) }
    }

    private func openStream() {
        opening = true
        let edge = maxEdge
        Task {
            var made: SCStream?
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
                guard let display = content.displays.first(where: { $0.displayID == CGMainDisplayID() }) else { throw CocoaError(.featureUnsupported) }
                let own = content.applications.filter { $0.processID == ProcessInfo.processInfo.processIdentifier }
                let cfg = SCStreamConfiguration()
                (cfg.width, cfg.height) = ScreenCaptureEngine.scaledDimensions(width: display.width, height: display.height, maxEdge: edge)
                cfg.pixelFormat = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange  // what the encoder works with
                cfg.minimumFrameInterval = CMTime(value: 1, timescale: 60)
                cfg.queueDepth = 8
                cfg.showsCursor = true
                let s = SCStream(filter: SCContentFilter(display: display, excludingApplications: own, exceptingWindows: []), configuration: cfg, delegate: self)
                try s.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
                try await s.startCapture()
                made = s
            } catch {
                NSLog("MiniSkydive recorder: %@", error.localizedDescription)
            }
            let s = made
            queue.async { [self] in
                opening = false
                if folder == nil {
                    if let s { Task { try? await s.stopCapture() } }
                } else if let s {
                    stream = s
                } else {
                    retryAt = Date().timeIntervalSince1970 + 10
                }
            }
        }
    }

    private func repeatLast() {
        if let p = lastPixels { append(p, at: Date().timeIntervalSince1970) }
    }

    private func append(_ pixels: CVPixelBuffer, at time: Double) {
        guard folder != nil, time > lastTime + 0.002 else { return }
        if writer != nil, time - started >= Self.segmentSeconds { finishSegment() }
        if writer == nil { beginSegment(CVPixelBufferGetWidth(pixels), CVPixelBufferGetHeight(pixels), at: time) }
        guard let input, let adaptor, input.isReadyForMoreMediaData else { return }
        if adaptor.append(pixels, withPresentationTime: CMTime(seconds: time - started, preferredTimescale: 90_000)) {
            lastTime = time
        } else {
            NSLog("MiniSkydive recorder: %@", writer?.error?.localizedDescription ?? "could not store a picture")
            finishSegment()
        }
    }

    private func beginSegment(_ width: Int, _ height: Int, at time: Double) {
        guard let folder else { return }
        started = (time * 1000).rounded(.down) / 1000
        let url = folder.appendingPathComponent("\(Int(started * 1000)).part")
        guard let w = try? AVAssetWriter(outputURL: url, fileType: .mp4) else { return }
        let i = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.hevc, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoQualityKey: 0.65, AVVideoMaxKeyFrameIntervalDurationKey: 2.0, AVVideoAllowFrameReorderingKey: false,
            ] as [String: Any],
        ])
        i.expectsMediaDataInRealTime = true
        let a = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: i, sourcePixelBufferAttributes: nil)
        guard w.canAdd(i) else { return }
        w.add(i)
        guard w.startWriting() else { return }
        w.startSession(atSourceTime: .zero)
        (writer, input, adaptor) = (w, i, a)
    }

    private func finishSegment() {
        guard let w = writer, let i = input else { return }
        (writer, input, adaptor) = (nil, nil, nil)
        i.markAsFinished()
        finishing += 1
        let part = w.outputURL
        let flush = flushFile
        w.finishWriting { [self] in
            queue.async { [self] in
                finishing -= 1
                if w.status == .completed {
                    try? FileManager.default.moveItem(at: part, to: part.deletingPathExtension().appendingPathExtension("mp4"))
                } else {
                    try? FileManager.default.removeItem(at: part)
                }
                if finishing == 0, let flush { try? FileManager.default.removeItem(at: flush) }
            }
        }
    }

    public func stream(_ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, sample.isValid, folder != nil,
              let info = (CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]])?.first,
              info[.status] as? Int == SCFrameStatus.complete.rawValue,
              let pixels = CMSampleBufferGetImageBuffer(sample) else { return }
        var time = Date().timeIntervalSince1970
        if let shown = (info[.displayTime] as? NSNumber)?.uint64Value {
            let age = CMClockMakeHostTimeFromSystemUnits(mach_absolute_time()).seconds - CMClockMakeHostTimeFromSystemUnits(shown).seconds
            if (0..<1).contains(age) { time -= age }
        }
        lastPixels = pixels
        append(pixels, at: time)
    }

    public func stream(_ stream: SCStream, didStopWithError error: Error) {
        queue.async { [self] in
            guard stream === self.stream else { return }
            NSLog("MiniSkydive recorder stopped: %@", error.localizedDescription)
            self.stream = nil
            finishSegment()
            lastPixels = nil
            retryAt = Date().timeIntervalSince1970 + 5  // the display slept, or the setup of screens changed
        }
    }
}
