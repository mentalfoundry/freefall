import Foundation
import FreefallCore
import Testing
@testable import FreefallApp

/// Settings > Models for Open WebUI and Lemonade: the address is kept per
/// server, goes to the brain the app starts, and is named in the disclosure.

@MainActor
@Test func theServerAddressIsKeptPerServerAndReachesTheBrain() {
    let state = onboardingState()
    state.applyBrainSettings = {}
    state.chooseModel("Open WebUI")
    #expect(state.model.isEmpty)  // no default: the user types a model their server has
    #expect(state.missingKey?.contains("model") == true)
    state.serverAddress = " 192.168.1.50:3000 "
    #expect(state.serverAddress == "192.168.1.50:3000")
    #expect(state.serverNeedsCleartext)
    #expect(state.brainArguments.suffix(2) == ["--base-url", "openwebui=http://192.168.1.50:3000/api"])
    state.allowCleartextServer = true
    #expect(state.brainArguments.last == "--allow-cleartext-base-url")

    // Lemonade keeps its own address; switching back finds Open WebUI's again.
    state.chooseModel("Lemonade")
    #expect(state.serverAddress.isEmpty && !state.allowCleartextServer)
    #expect(!state.brainArguments.contains("--base-url"))
    state.chooseModel("Open WebUI")
    #expect(state.serverAddress == "192.168.1.50:3000" && state.allowCleartextServer)
}

@MainActor
@Test func aServerOnAnotherComputerIsNamedSoTheDisclosureAsksAgain() {
    let state = onboardingState()
    state.applyBrainSettings = {}
    state.chooseModel("Open WebUI")
    state.serverAddress = "http://laptop.lan:3000"
    #expect(state.recipients(includeLive: false).contains("the Open WebUI server at laptop.lan"))
    // The Ollama card is not described with Open WebUI's address.
    #expect(state.localBaseURL(for: "Local") != "http://laptop.lan:3000/api")
}

@MainActor
@Test func onboardingAsksForTheAddressTheOptInAndTheKey() async {
    let state = onboardingState()
    state.applyBrainSettings = {}
    state.agentAccounts = [.codex: .missing, .claude: .missing, .antigravity: .missing]  // Configure manually is open
    state.chooseModel("Open WebUI")
    var labels = await spoken(.agent, state).map(\.label)
    #expect(labels.contains("Open WebUI address") && labels.contains("Open WebUI API key"))
    #expect(!labels.contains("Allow an unencrypted connection"))  // nothing to allow on this Mac
    state.serverAddress = "192.168.1.50:3000"
    labels = await spoken(.agent, state).map(\.label)
    #expect(labels.contains("Allow an unencrypted connection"))
}

@MainActor
@Test func theLiveModelChoiceIsKeptAndOnlyAppChoicesAreTaken() {
    let state = onboardingState()
    state.setLiveProvider("local")
    #expect(state.localLive && state.liveProvider == "local")
    state.setLiveProvider("fake:fixture")  // not offered in the app: back to the default
    #expect(!state.localLive && state.liveProvider == LiveProviders.appDefault)
}
