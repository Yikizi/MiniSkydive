import CoreMedia
import CoreVideo
import Foundation
import ScreenCaptureKit

/// Memory shared with the planner's scripts: a header, then a ring of BGRA pictures.
/// The Python side is `skydive_agent/script_lib/hands.py` (reader) and `actions/screen_feed.py` (creates the memory).
///
/// Header, little endian: 0 magic u32, 4 state u32 (0 starting, 1 live, 2 failed), 8 width u32, 12 height u32,
/// 16 slots u32, 24 published u64, 32 heartbeat f64 (unix time), 64 + 16*i: number u64 and time f64 of slot i.
/// Picture n (from 1) is in slot (n-1) % slots. A slot's number is 0 while it is being written.
public final class ScreenFeedMemory {
    public static let magic: UInt32 = 0x4B53_4D46
    public static let headerBytes = 4096

    public let width: Int
    public let height: Int
    public let slots: Int
    private let base: UnsafeMutableRawPointer
    private let length: Int
    private let owned: Bool
    private var published: UInt64 = 0

    /// Over memory the caller keeps alive (tests).
    public init?(base: UnsafeMutableRawPointer, length: Int, owned: Bool = false) {
        guard length >= Self.headerBytes, base.load(as: UInt32.self) == Self.magic else { return nil }
        let w = Int(base.load(fromByteOffset: 8, as: UInt32.self))
        let h = Int(base.load(fromByteOffset: 12, as: UInt32.self))
        let n = Int(base.load(fromByteOffset: 16, as: UInt32.self))
        guard (2...8192).contains(w), (2...8192).contains(h), (2...240).contains(n),
              length >= Self.headerBytes + w * h * 4 * n else { return nil }
        (self.base, self.length, self.owned) = (base, length, owned)
        (width, height, slots) = (w, h, n)
    }

    /// Open memory the backend created.
    public static func open(name: String) -> ScreenFeedMemory? {
        // shm_open is variadic in C, so Swift hides it. Without O_CREAT it takes two arguments.
        typealias Open = @convention(c) (UnsafePointer<CChar>, Int32) -> Int32
        guard let symbol = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "shm_open") else { return nil }
        let fd = name.withCString { unsafeBitCast(symbol, to: Open.self)($0, O_RDWR) }
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_uid == getuid(), info.st_size > 0,
              let p = mmap(nil, Int(info.st_size), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0), p != MAP_FAILED else { return nil }
        guard let memory = ScreenFeedMemory(base: p, length: Int(info.st_size), owned: true) else {
            munmap(p, Int(info.st_size))
            return nil
        }
        return memory
    }

    deinit { if owned { munmap(base, length) } }

    public func setState(_ state: UInt32) {
        base.storeBytes(of: state, toByteOffset: 4, as: UInt32.self)
        beat()
    }

    public func beat() {
        base.storeBytes(of: Date().timeIntervalSince1970, toByteOffset: 32, as: Double.self)
    }

    public func publish(_ pixels: UnsafeRawPointer, bytesPerRow: Int, time: Double) {
        published += 1
        let slot = Int((published - 1) % UInt64(slots))
        let entry = 64 + 16 * slot
        let row = width * 4
        let to = base + Self.headerBytes + slot * row * height
        base.storeBytes(of: 0, toByteOffset: entry, as: UInt64.self)
        OSMemoryBarrier()
        if bytesPerRow == row {
            memcpy(to, pixels, row * height)
        } else {
            for y in 0..<height { memcpy(to + y * row, pixels + y * bytesPerRow, row) }
        }
        base.storeBytes(of: time, toByteOffset: entry + 8, as: Double.self)
        OSMemoryBarrier()
        base.storeBytes(of: published, toByteOffset: entry, as: UInt64.self)
        base.storeBytes(of: published, toByteOffset: 24, as: UInt64.self)
        beat()
    }
}

/// Wakes whoever waits for a picture (`script_lib/calm.py`), so that nobody has to look again and again.
@_silgen_name("notify_post") private func postNotification(_ name: UnsafePointer<CChar>) -> UInt32

/// A live picture of the main display for scripts, only while they need it: up to 60 pictures a second, each with
/// the time it was on the screen. The app captures because macOS lets a script's own capture hang.
public final class ScreenFeed: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    private let queue = DispatchQueue(label: "ai.miniskydive.feed", qos: .userInteractive)
    private var memory: ScreenFeedMemory?  // these four only on `queue`
    private var stream: SCStream?
    private var timer: DispatchSourceTimer?
    private var name = ""

    public func start(name: String) {
        queue.async { [self] in
            guard name != self.name else { return }
            end()
            guard let memory = ScreenFeedMemory.open(name: name) else {
                NSLog("MiniSkydive feed: cannot open the shared memory")
                return
            }
            self.name = name
            self.memory = memory
            let beats = DispatchSource.makeTimerSource(queue: queue)
            beats.schedule(deadline: .now(), repeating: 0.25)
            beats.setEventHandler { [weak self] in self?.memory?.beat() }
            beats.resume()
            timer = beats
            Task { await self.open(name: name, width: memory.width, height: memory.height) }
        }
    }

    public func stop() {
        queue.async { self.end() }
    }

    private func end() {
        timer?.cancel()
        timer = nil
        let old = stream
        stream = nil
        memory?.setState(2)
        memory = nil
        name = ""
        if let old { Task { try? await old.stopCapture() } }
    }

    private func open(name: String, width: Int, height: Int) async {
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            guard let display = content.displays.first(where: { $0.displayID == CGMainDisplayID() }) else {
                throw CocoaError(.featureUnsupported)
            }
            // Our own bar would hide what is under it.
            let own = content.applications.filter { $0.processID == ProcessInfo.processInfo.processIdentifier }
            let cfg = SCStreamConfiguration()
            cfg.width = width
            cfg.height = height
            cfg.pixelFormat = kCVPixelFormatType_32BGRA
            cfg.colorSpaceName = CGColorSpace.sRGB
            cfg.minimumFrameInterval = CMTime(value: 1, timescale: 60)
            cfg.queueDepth = 6
            cfg.showsCursor = false
            let made = SCStream(
                filter: SCContentFilter(display: display, excludingApplications: own, exceptingWindows: []),
                configuration: cfg, delegate: self
            )
            try made.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
            let wanted = queue.sync { () -> Bool in
                guard self.name == name else { return false }
                stream = made
                return true
            }
            guard wanted else { return }
            try await made.startCapture()
            queue.async {  // it may have been stopped while it was starting
                if self.stream !== made { Task { try? await made.stopCapture() } }
            }
        } catch {
            NSLog("MiniSkydive feed: %@", error.localizedDescription)
            queue.async { if self.name == name { self.end() } }
        }
    }

    public func stream(_ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, sample.isValid, stream === self.stream, let memory,
              let info = (CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false)
                  as? [[SCStreamFrameInfo: Any]])?.first,
              info[.status] as? Int == SCFrameStatus.complete.rawValue,
              let pixels = CMSampleBufferGetImageBuffer(sample) else { return }
        CVPixelBufferLockBaseAddress(pixels, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        guard let from = CVPixelBufferGetBaseAddress(pixels), CVPixelBufferGetWidth(pixels) == memory.width,
              CVPixelBufferGetHeight(pixels) == memory.height else { return }
        var time = Date().timeIntervalSince1970
        if let shown = (info[.displayTime] as? NSNumber)?.uint64Value {
            let age = CMClockMakeHostTimeFromSystemUnits(mach_absolute_time()).seconds
                - CMClockMakeHostTimeFromSystemUnits(shown).seconds
            if (0..<1).contains(age) { time -= age }
        }
        memory.publish(from, bytesPerRow: CVPixelBufferGetBytesPerRow(pixels), time: time)
        memory.setState(1)
        _ = postNotification("ai.miniskydive.feed" + name)
    }

    public func stream(_ stream: SCStream, didStopWithError error: Error) {
        NSLog("MiniSkydive feed stopped: %@", error.localizedDescription)
        queue.async { if stream === self.stream { self.end() } }
    }
}
