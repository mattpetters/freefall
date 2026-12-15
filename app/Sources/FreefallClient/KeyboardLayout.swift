import Carbon
import Foundation
import FreefallCore

/// Maps characters to virtual key codes for the user's current keyboard
/// layout. Virtual key codes are positions, not letters: on AZERTY, code 0 is
/// "q", so `press cmd+a` must not send code 0 blindly (that would be cmd+q).
///
/// Carbon's input-source calls (`TISCopyCurrentKeyboardLayoutInputSource`,
/// `TISGetInputSourceProperty`) must run on the main thread; macOS kills the
/// app with a `dispatch_assert_queue` failure otherwise. The table is built
/// on the main thread only, and `keyCode(for:)` just reads the cached copy, so
/// background callers (the executor queue) are safe.
public final class KeyboardLayout: @unchecked Sendable {
    public static let shared = KeyboardLayout()

    private var cache: [String: UInt16] = [:]
    private var layoutID = ""
    private var built = false
    private let lock = NSLock()
    private var observer: NSObjectProtocol?

    init() {
        if Thread.isMainThread { rebuild() }
        observer = DistributedNotificationCenter.default().addObserver(
            forName: Notification.Name(kTISNotifySelectedKeyboardInputSourceChanged as String),
            object: nil,
            queue: nil
        ) { [weak self] _ in
            // The notification can arrive on any thread; TIS needs the main one.
            DispatchQueue.main.async { self?.rebuild() }
        }
    }

    deinit {
        if let observer { DistributedNotificationCenter.default().removeObserver(observer) }
    }

    /// Build the table now. Call from the main thread at launch.
    public func warm() {
        if Thread.isMainThread { rebuild() } else { warmOnMain() }
    }

    /// Key code that types `char` (lowercase, no modifiers) on the current
    /// layout, or nil when no single key does.
    public func keyCode(for char: String) -> UInt16? {
        let key = char.lowercased()
        lock.lock()
        var code = cache[key]
        let needBuild = !built
        lock.unlock()
        if needBuild {
            // First lookup happened before the table existed: build it on the
            // main thread, then read again. The lock is not held across the hop.
            warmOnMain()
            lock.lock()
            code = cache[key]
            lock.unlock()
        }
        return code
    }

    /// Resolve a grammar key name: character keys go through the layout,
    /// named keys (return, tab, arrows, F-keys, modifiers) keep their fixed codes.
    public func resolve(_ key: String) -> UInt16? {
        if key.count == 1 { return keyCode(for: key) }
        return Keys.codes[key]
    }

    private func warmOnMain() {
        if Thread.isMainThread {
            rebuild()
        } else {
            DispatchQueue.main.sync { self.rebuild() }
        }
    }

    /// Main thread only.
    private func rebuild() {
        var id = ""
        var table: [String: UInt16] = [:]
        if let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue() {
            id = (TISGetInputSourceProperty(source, kTISPropertyInputSourceID)).map {
                Unmanaged<CFString>.fromOpaque($0).takeUnretainedValue() as String
            } ?? ""
            table = Self.table(for: source)
        }
        lock.lock()
        layoutID = id
        cache = table
        built = true
        lock.unlock()
    }

    static func table(for source: TISInputSource) -> [String: UInt16] {
        guard let raw = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return [:] }
        let data = Unmanaged<CFData>.fromOpaque(raw).takeUnretainedValue() as Data
        var out: [String: UInt16] = [:]
        data.withUnsafeBytes { (buf: UnsafeRawBufferPointer) in
            guard let layout = buf.baseAddress?.assumingMemoryBound(to: UCKeyboardLayout.self) else { return }
            for code in UInt16(0)..<UInt16(128) {
                var dead: UInt32 = 0
                var chars = [UniChar](repeating: 0, count: 4)
                var len = 0
                let err = UCKeyTranslate(layout, code, UInt16(kUCKeyActionDown), 0, UInt32(LMGetKbdType()),
                                         OptionBits(kUCKeyTranslateNoDeadKeysMask), &dead, chars.count, &len, &chars)
                guard err == noErr, len == 1 else { continue }
                let s = String(utf16CodeUnits: chars, count: len).lowercased()
                // Keep the first (lowest) code for a character; skip control chars.
                if out[s] == nil, let u = s.unicodeScalars.first, u.value >= 0x20 { out[s] = code }
            }
        }
        return out
    }

    public var currentLayoutID: String {
        lock.lock()
        var id = layoutID
        let needBuild = !built
        lock.unlock()
        if needBuild {
            warmOnMain()
            lock.lock()
            id = layoutID
            lock.unlock()
        }
        return id
    }
}
