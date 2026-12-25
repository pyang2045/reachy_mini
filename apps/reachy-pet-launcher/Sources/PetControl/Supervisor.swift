import Combine
import Foundation

public enum Version: String, CaseIterable, Sendable {
    case taiwanese, qwen, apple
}

public enum PetState: Equatable, Sendable, CustomStringConvertible {
    case stopped
    case asking(Version)
    case starting(Version)
    case ready(Version)
    case stopping(Version)
    case problem(String)

    /// The line `reachy-pet status` prints. The script matches on its first word.
    public var description: String {
        switch self {
        case .stopped: "stopped"
        case .asking(let version): "asking for camera and microphone permission, to start \(version.rawValue)"
        case .starting(let version): "starting \(version.rawValue)"
        case .ready(let version): "ready \(version.rawValue)"
        case .stopping(let version): "stopping \(version.rawValue)"
        case .problem(let why): "problem: \(why)"
        }
    }

    public var isRunning: Bool {
        switch self {
        case .stopped, .problem: false
        default: true
        }
    }
}

/// Runs at most one pet at a time, as a child process of this app.
///
/// macOS charges camera and microphone use to the app that started a process, so
/// the pet can use both only while this app is its ancestor.
@MainActor
public final class Supervisor: ObservableObject {
    @Published public private(set) var state = PetState.stopped

    private let script: URL
    private let environment: [String: String]
    private let askAccess: () async -> String?
    private var process: Process?
    private var problem: String?

    /// `askAccess` asks for the camera and microphone, and returns what is missing, if anything.
    public init(
        script: URL,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        askAccess: @escaping () async -> String?
    ) {
        self.script = script
        self.environment = environment
        self.askAccess = askAccess
    }

    /// Begins to start a version. Returns why it cannot, or nil.
    @discardableResult
    public func start(_ version: Version) -> String? {
        guard !state.isRunning else { return "the pet is already running: \(state)" }
        state = .asking(version)
        Task {
            let missing = await askAccess()
            guard state == .asking(version) else { return }
            if let missing {
                state = .problem(missing)
            } else {
                launch(version)
            }
        }
        return nil
    }

    /// Begins to stop the pet and then the robot. Does nothing when neither runs.
    public func stop() {
        switch state {
        case .asking: state = .stopped
        case .starting(let version), .ready(let version):
            state = .stopping(version)
            process?.terminate()
        case .problem: state = .stopped
        case .stopped, .stopping: break
        }
    }

    private func launch(_ version: Version) {
        let output = Pipe()
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/bash")
        process.arguments = [script.path, version.rawValue]
        process.environment = environment
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        process.qualityOfService = .userInteractive
        problem = nil
        do {
            try process.run()
        } catch {
            state = .problem(error.localizedDescription)
            return
        }
        self.process = process
        state = .starting(version)

        // Lines and the end come from one thread, so the end is always handled last.
        let reading = output.fileHandleForReading
        Thread.detachNewThread {
            var buffer = Data()
            while case let chunk = reading.availableData, !chunk.isEmpty {
                buffer.append(chunk)
                while let end = buffer.firstIndex(of: 0x0A) {
                    let line = String(decoding: buffer[..<end], as: UTF8.self)
                    buffer = Data(buffer[(end + 1)...])
                    DispatchQueue.main.async { self.handle(line, version) }
                }
            }
            process.waitUntilExit()
            let status = process.terminationStatus
            DispatchQueue.main.async { self.ended(status) }
        }
    }

    private func handle(_ line: String, _ version: Version) {
        if line == "READY", state == .starting(version) {
            state = .ready(version)
        } else if line.hasPrefix("PROBLEM: ") {
            problem = String(line.dropFirst("PROBLEM: ".count))
            state = .stopping(version)
        }
    }

    private func ended(_ status: Int32) {
        process = nil
        if let problem {
            state = .problem(problem)
        } else if status == 0 {
            state = .stopped
        } else {
            state = .problem("the start script ended with status \(status).")
        }
    }
}
