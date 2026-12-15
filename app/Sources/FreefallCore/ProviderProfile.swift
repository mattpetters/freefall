import Foundation

/// A saved Chat Completions endpoint. Credentials are keyed by UUID, never encoded.
public struct ProviderProfile: Codable, Equatable, Identifiable, Sendable {
    public let id: UUID
    public let name: String
    public let address: String
    public let model: String
    public var account: String { "Freefall.profile." + id.uuidString }

    public init?(name: String, address: String, model: String) {
        let title = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let model = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty, title.count <= 48, title.lowercased() != "local",
              !BrainLaunch.builtins.contains(where: { $0.name.lowercased() == title.lowercased() }),
              let normalized = BrainLaunch.normalizedBaseURL(address),
              let u = URL(string: normalized),
              u.scheme == "https" || BrainLaunch.localEndpoint(normalized) != nil else { return nil }
        self.id = UUID()
        self.name = title
        self.address = normalized
        self.model = model
    }

    public static var saved: [Self] {
        get {
            guard let data = UserDefaults.standard.data(forKey: "providerProfiles") else { return [] }
            return (try? JSONDecoder().decode([Self].self, from: data)) ?? []
        }
        set { UserDefaults.standard.set(try? JSONEncoder().encode(newValue), forKey: "providerProfiles") }
    }

    var provider: BrainLaunch.Provider {
        .init(name: name, vendor: "profile", keyAccount: account, defaultModel: model,
              keyHint: "OpenAI-compatible vision and tools", baseURL: address)
    }
}
