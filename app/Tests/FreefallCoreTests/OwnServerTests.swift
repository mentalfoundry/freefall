import Foundation
import Testing
@testable import FreefallCore

/// Open WebUI and Lemonade: model servers the user runs, on this Mac or another computer.
@Suite struct OwnServerTests {
    let webui = BrainLaunch.provider(named: "Open WebUI")
    let lemonade = BrainLaunch.provider(named: "Lemonade")

    @Test func bothAreOfferedWithTheirBrainVendor() {
        #expect(webui.vendor == "openwebui" && webui.keyAccount == "OPENWEBUI_API_KEY")
        #expect(lemonade.vendor == "lemonade" && lemonade.keyAccount == nil)
        #expect(BrainLaunch.spec(provider: "Open WebUI", model: " llava ") == "openwebui:llava")
        #expect(BrainLaunch.provider(named: "Local").server == nil)
    }

    @Test func theTypedAddressGetsTheAPIPath() throws {
        let s = try #require(webui.server)
        #expect(s.brainURL(address: "") == nil)
        #expect(s.brainURL(address: "  ") == nil)
        #expect(s.brainURL(address: "192.168.1.50:3000") == "http://192.168.1.50:3000/api")
        #expect(s.brainURL(address: "http://laptop.lan:3000/") == "http://laptop.lan:3000/api")
        #expect(s.brainURL(address: "https://webui.example.com/api") == "https://webui.example.com/api")
        #expect(try #require(lemonade.server).brainURL(address: "http://pc:13305") == "http://pc:13305/v1")
    }

    @Test func cleartextIsOnlyHTTPToAnotherComputer() throws {
        let s = try #require(webui.server)
        #expect(s.isCleartextRemote(address: "192.168.1.50:3000"))
        #expect(s.isCleartextRemote(address: "http://laptop.local:3000"))
        #expect(!s.isCleartextRemote(address: "https://laptop.local"))
        #expect(!s.isCleartextRemote(address: "http://localhost:3000"))
        #expect(!s.isCleartextRemote(address: "http://127.0.0.1:3000"))
        #expect(!s.isCleartextRemote(address: ""))
    }

    @Test func brainArgumentsCarryTheAddressAndTheOptInOnlyWhenNeeded() {
        #expect(BrainLaunch.serverArguments(provider: "Open WebUI", address: "", allowCleartext: true) == [])
        #expect(BrainLaunch.serverArguments(provider: "Open WebUI", address: "192.168.1.50:3000", allowCleartext: false)
            == ["--base-url", "openwebui=http://192.168.1.50:3000/api"])
        #expect(BrainLaunch.serverArguments(provider: "Open WebUI", address: "192.168.1.50:3000", allowCleartext: true)
            == ["--base-url", "openwebui=http://192.168.1.50:3000/api", "--allow-cleartext-base-url"])
        // Allowed but not needed (https): the opt-in is not passed.
        #expect(BrainLaunch.serverArguments(provider: "Lemonade", address: "https://pc.lan", allowCleartext: true)
            == ["--base-url", "lemonade=https://pc.lan/v1"])
        #expect(BrainLaunch.serverArguments(provider: "OpenAI", address: "192.168.1.50", allowCleartext: true) == [])
    }

    @Test func theBrainsCleartextRefusalIsExplained() {
        let tail = "--base-url: base URL for 'openwebui' uses cleartext http:// to '192.168.1.50', which would send keys"
        #expect(BrainLaunch.explain(logTail: tail, port: 8765).contains("Settings > Models"))
    }

    @Test func aServerOnAnotherComputerIsNamedAsARecipient() {
        #expect(Disclosure.recipients(provider: "Open WebUI", liveProvider: nil, openAIKey: false,
                                      localBaseURL: "http://192.168.1.50:3000/api") == ["the Open WebUI server at 192.168.1.50"])
        #expect(Disclosure.recipients(provider: "Lemonade", liveProvider: nil, openAIKey: false,
                                      localBaseURL: "http://pc.lan:13305/v1") == ["the Lemonade server at pc.lan"])
        #expect(Disclosure.notesRecipient(provider: "Open WebUI", model: "llava", localBaseURL: "http://laptop.lan/api")
            == "the Open WebUI server at laptop.lan")
    }

    @Test func aServerOnThisMacStaysOnThisMac() {
        for base in [nil, "http://localhost:3000/api", "http://127.0.0.1:13305/v1"] {
            #expect(Disclosure.recipients(provider: "Open WebUI", liveProvider: nil, openAIKey: false, localBaseURL: base).isEmpty)
            #expect(Disclosure.recipients(provider: "Lemonade", liveProvider: nil, openAIKey: false, localBaseURL: base).isEmpty)
        }
        #expect(Disclosure.serverName(provider: "Local") == "Ollama")
        #expect(Disclosure.serverName(provider: "OpenAI") == nil)
    }

    @Test func theOpenWebUIKeyIsCheckedAtTheServer() {
        guard case .send(let r, let custom) = KeyCheck.plan(provider: "Open WebUI", key: "sk-x",
                                                           baseURL: "http://192.168.1.50:3000/api", allowCleartext: true)
        else { Issue.record("no check request"); return }
        #expect(custom && r.url?.absoluteString == "http://192.168.1.50:3000/api/models")
        #expect(r.value(forHTTPHeaderField: "Authorization") == "Bearer sk-x")
        // Without the opt-in the key never crosses the network unencrypted: saved unchecked.
        #expect(KeyCheck.plan(provider: "Open WebUI", key: "sk-x", baseURL: "http://192.168.1.50:3000/api") == .saveUnchecked)
    }
}

/// Local Live: Live with speech-to-text on this Mac and the planner's model.
@Suite struct LocalLiveChoiceTests {
    @Test func localIsALiveChoiceOfItsOwn() {
        #expect(LiveProviders.forApp("local") == "local")
        #expect(LiveProviders.isLocal("local") && LiveProviders.isLocal("LOCAL"))
        #expect(!LiveProviders.isLocal(LiveProviders.appDefault) && !LiveProviders.isLocal(nil))
        #expect(!LiveProviders.isLocal("fake:fixture"))  // not an app choice: the default instead
    }

    @Test func localLiveAddsNoRealtimeCompany() {
        let withLive = Disclosure.recipients(provider: "Open WebUI", liveProvider: "local", openAIKey: false,
                                             localBaseURL: "http://192.168.1.50:3000/api", voiceLocal: true)
        #expect(withLive == ["the Open WebUI server at 192.168.1.50"])
        #expect(Disclosure.recipients(provider: "Lemonade", liveProvider: "local", openAIKey: false,
                                      localBaseURL: nil, voiceLocal: true).isEmpty)
        // A cloud Live model is still named.
        #expect(Disclosure.recipients(provider: "Lemonade", liveProvider: LiveProviders.appDefault, openAIKey: false)
            == ["Google"])
    }
}
