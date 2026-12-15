import FreefallClient
import FreefallCore
import SwiftUI

/// Address, loaded models and optional key for a server you run yourself
/// (Atomic Chat, oMLX, LM Studio, Ollama or any OpenAI-compatible one).
struct ServerFields: View {
    @ObservedObject var state: AppState
    @State var address = ""
    @State var key = ""
    @State var badAddress = false

    var p: BrainLaunch.Provider { BrainLaunch.provider(named: state.provider) }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                TextField("Address", text: $address).font(T.mono).textFieldStyle(.roundedBorder)
                    .onSubmit(apply).accessibilityLabel("Server address")
                Menu(state.serverModels.isEmpty ? "Models" : "\(state.serverModels.count) model\(state.serverModels.count == 1 ? "" : "s")") {
                    ForEach(state.serverModels, id: \.self) { id in
                        Button(id) { state.model = id; state.brainSettingsChanged() }
                    }
                    if !state.serverModels.isEmpty { Divider() }
                    Button("Refresh", action: apply)
                }
                .frame(width: 110)
                Button("Connect", action: apply)
            }
            if let account = p.keyAccount, state.serverNote?.hasSuffix("needs a key") == true {
                HStack(spacing: 8) {
                    SecureField("Paste the \(p.name) key", text: $key).textFieldStyle(.roundedBorder)
                    Button("Save") {
                        let k = key.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !k.isEmpty, KeychainStore.save(k, account: account) else { return }
                        key = ""
                        apply()
                    }.disabled(key.isEmpty)
                }
            }
            if badAddress || state.serverNote != nil {
                Text(badAddress ? "That is not a server address" : state.serverNote ?? "").font(T.caption).foregroundStyle(P.ink2)
            }
        }
        .onAppear {
            address = state.serverURL(p)
            state.refreshModels()
        }
    }

    func apply() {
        badAddress = !state.setServerURL(address, for: p)
        guard !badAddress else { return }
        address = state.serverURL(p)
        state.refreshModels()
        state.brainSettingsChanged()
    }
}
