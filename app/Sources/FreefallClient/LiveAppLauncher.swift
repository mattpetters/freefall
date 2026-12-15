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

    static func resolve(_ name: String, target: String?) -> (URL, String, AXNode?)? {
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
        for dir in ["/Applications", "/System/Applications", "/System/Applications/Utilities",
                    NSHomeDirectory() + "/Applications"] {
            let root = URL(fileURLWithPath: dir)
            let apps = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
            if let url = apps.first(where: { $0.lastPathComponent.caseInsensitiveCompare(name + ".app") == .orderedSame }),
               let hit = match(url) { return hit }
        }
        return nil
    }
}
