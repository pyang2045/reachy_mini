import AVFoundation
import Combine
import PetControl
import SwiftUI

extension Version {
    var title: String {
        switch self {
        case .taiwanese: "台語"
        case .qwen: "Qwen"
        case .apple: "Apple"
        }
    }
}

extension PetState {
    var words: String {
        switch self {
        case .stopped: "Reachy is asleep."
        case .asking: "Click Allow for the camera and the microphone."
        case .starting(let version): "Starting \(version.title). Keep the space around Reachy clear."
        case .ready(let version): "\(version.title) is ready. Just talk to Reachy."
        case .stopping: "Stopping. Reachy is going to sleep."
        case .problem(let why): "Problem: \(why)"
        }
    }
}

/// Asks macOS for both permissions. Returns what is missing, or nil.
func askAccess() async -> String? {
    var missing: [String] = []
    if await !AVCaptureDevice.requestAccess(for: .video) { missing.append("camera") }
    if await !AVCaptureDevice.requestAccess(for: .audio) { missing.append("microphone") }
    guard !missing.isEmpty else { return nil }
    return "Reachy Pet may not use the \(missing.joined(separator: " or ")). "
        + "Allow it in System Settings, Privacy & Security."
}

struct PetView: View {
    @ObservedObject var pet: Supervisor
    let logs: URL

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(pet.state.words)
                .font(.title3)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
            HStack {
                ForEach(Version.allCases, id: \.self) { version in
                    Button("Start \(version.title)") { pet.start(version) }
                        .disabled(pet.state.isRunning)
                }
            }
            HStack {
                Button("Stop") { pet.stop() }
                    .disabled(!pet.state.isRunning)
                Spacer()
                Button("Show logs") { NSWorkspace.shared.open(logs) }
            }
        }
        .controlSize(.large)
        .padding(20)
        .frame(width: 420)
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    static let home = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["REACHY_PET_HOME"] ?? NSHomeDirectory() + "/.reachy-pet")

    let pet = Supervisor(
        script: Bundle.main.url(forResource: "run-pet", withExtension: "sh")!, askAccess: askAccess)
    private var server: ControlServer?
    private var watching: AnyCancellable?
    private var awake: NSObjectProtocol?

    func applicationDidFinishLaunching(_: Notification) {
        do {
            server = try ControlServer(path: Self.home.path + "/control.sock") { [pet] in pet.answer($0) }
        } catch {
            NSLog("The control socket did not open: \(error)")
            NSApp.terminate(nil)
        }
        watching = pet.$state.sink { [weak self] in self?.follow($0) }
    }

    func applicationShouldTerminate(_: NSApplication) -> NSApplication.TerminateReply {
        guard pet.state.isRunning else { return .terminateNow }
        pet.stop()
        return pet.state.isRunning ? .terminateLater : .terminateNow
    }

    private func follow(_ state: PetState) {
        if state.isRunning, awake == nil {
            // App Nap or sleep would slow or stop the pet with the app.
            awake = ProcessInfo.processInfo.beginActivity(
                options: [.userInitiated, .idleSystemSleepDisabled], reason: "Reachy is awake")
        } else if !state.isRunning {
            awake.map(ProcessInfo.processInfo.endActivity)
            awake = nil
            // Ignored by macOS unless a quit is waiting for the pet to stop.
            NSApp.reply(toApplicationShouldTerminate: true)
        }
    }
}

struct ReachyPetApp: App {
    @NSApplicationDelegateAdaptor private var delegate: AppDelegate

    var body: some Scene {
        Window("Reachy Pet", id: "main") {
            PetView(pet: delegate.pet, logs: AppDelegate.home.appendingPathComponent("logs"))
        }
        .windowResizability(.contentSize)
    }
}

ReachyPetApp.main()
