import AppKit
import ApplicationServices

/// Resolve installed applications only. Never open a document, URL, or arbitrary path from speech.
enum LiveAppLauncher {
    static func allowed(_ name: String, bundle: String, target: String?) -> Bool {
        guard !name.isEmpty, name.count <= 80, !name.contains("/"), !name.contains(":"),
              !name.contains("\n"), !bundle.isEmpty, bundle != Bundle.main.bundleIdentifier else { return false }
        guard let target else { return true }
        return target.lowercased() == bundle.lowercased() || target.lowercased() == name.lowercased()
    }

    static func nameKey(_ value: String) -> String {
        let lower = value.trimmingCharacters(in: .whitespaces).lowercased()
        let stem = lower.hasSuffix(".app") ? String(lower.dropLast(4)) : lower
        return stem.filter { !$0.isWhitespace }
    }

    static func resolve(_ name: String, target: String?) -> (URL, String, AXNode?)? {
        let key = nameKey(name)
        guard !key.isEmpty else { return nil }
        func match(_ url: URL, item: AXNode? = nil) -> (URL, String, AXNode?)? {
            guard url.isFileURL, url.pathExtension == "app",
                  let id = Bundle(url: url)?.bundleIdentifier,
                  allowed(name, bundle: id, target: target) else { return nil }
            return (url, id, item)
        }
        if let dock = NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.dock").first {
            let root = AXNode.application(pid: dock.processIdentifier)
            for list in root.children where list.role == "AXList" {
                for item in list.children where item.subrole == "AXApplicationDockItem" &&
                    item.title.caseInsensitiveCompare(name) == .orderedSame {
                    if let url = item.attr(kAXURLAttribute) as? URL, let hit = match(url, item: item) { return hit }
                }
            }
        }
        if let app = Apps.find(name), app.activationPolicy == .regular,
           let url = app.bundleURL, let hit = match(url) { return hit }
        var candidates = Set<URL>()
        for dir in ["/Applications", "/System/Applications", "/System/Applications/Utilities",
                    NSHomeDirectory() + "/Applications"] {
            let root = URL(fileURLWithPath: dir)
            let apps = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: [.localizedNameKey])) ?? []
            if let url = apps.first(where: { $0.lastPathComponent.caseInsensitiveCompare(name + ".app") == .orderedSame }),
               let hit = match(url) { return hit }
            for url in apps where url.pathExtension == "app" {
                let title = (try? url.resourceValues(forKeys: [.localizedNameKey]))?.localizedName
                if nameKey(url.lastPathComponent) == key || title.map(nameKey) == key {
                    candidates.insert(url)
                }
            }
        }
        // Launch Services also knows apps installed outside the standard folders.
        if candidates.isEmpty, !name.contains("/"), !name.contains(":"),
           let path = NSWorkspace.shared.fullPath(forApplication: name) {
            let url = URL(fileURLWithPath: path)
            if nameKey(url.lastPathComponent) == key { return match(url) }
        }
        guard candidates.count == 1, let url = candidates.first else { return nil }
        return match(url)
    }
}
