import Foundation
import Testing

@testable import PetControl

private let package = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

/// A pet home whose robot and pet are stand-ins, so that nothing moves.
///
/// Everything else is real: the start script, its child processes and their signals.
@MainActor
private final class Stage {
    // Short, because a socket path may have at most 103 characters.
    let home = URL(fileURLWithPath: "/tmp/rp-\(UUID().uuidString.prefix(8))")
    let port: Int
    private static var nextPort = Int.random(in: 20000..<40000)

    init(robot: Bool = true) throws {
        port = Self.nextPort // the tests run side by side, so no two may share a port
        Self.nextPort += 2
        for copy in ["taiwanese", "pet"] {
            let folder = home.appendingPathComponent(copy)
            try FileManager.default.createDirectory(
                at: folder.appendingPathComponent("src/apps/reachy-bridge"), withIntermediateDirectories: true)
            let bin = folder.appendingPathComponent("venv/bin")
            try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
            let python = bin.appendingPathComponent("python")
            try Self.standIn.write(to: python, atomically: true, encoding: .utf8)
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: python.path)
        }
        let serial = robot ? "/dev/null" : "/dev/no-robot-here"
        try "SERIAL=\(serial)\nDAEMON_PORT=\(port)\nPET_PORT=\(port + 1)\n"
            .write(to: home.appendingPathComponent("config"), atomically: true, encoding: .utf8)
    }

    /// Plays the robot software or the pet, by the program it is asked to run.
    static let standIn = """
        #!/bin/bash
        home=$REACHY_PET_HOME
        case "$1" in *reachy-mini-daemon) who=robot ;; *) who=pet ;; esac
        trap 'echo "$who stops" >>"$home/events"; exit 0' TERM
        echo "$who starts" >>"$home/events"
        echo "$who $$ brain=$REACHY_PET_BRAIN settings=$REACHY_PET_SETTINGS" >>"$home/seen"
        [ -e "$home/$who-says" ] && { cat "$home/$who-says"; [ -e "$home/$who-stays" ] || exit 3; }
        [ -e "$home/$who-says" ] || echo "Daemon started successfully Devices: Voice chat ready"
        while :; do sleep 0.1; done
        """

    func write(_ name: String, _ text: String = "") throws {
        try text.write(to: home.appendingPathComponent(name), atomically: true, encoding: .utf8)
    }

    func read(_ name: String) -> String {
        (try? String(contentsOf: home.appendingPathComponent(name), encoding: .utf8)) ?? ""
    }

    var environment: [String: String] {
        ProcessInfo.processInfo.environment.merging(["REACHY_PET_HOME": home.path]) { $1 }
    }

    func supervisor(missing: String? = nil) -> Supervisor {
        Supervisor(
            script: package.appendingPathComponent("run-pet.sh"), environment: environment,
            askAccess: { missing })
    }

    /// Runs the command a person or Claude types.
    func command(_ arguments: String...) async throws -> (output: String, status: Int32) {
        let process = Process()
        let output = Pipe()
        process.executableURL = package.appendingPathComponent("reachy-pet")
        process.arguments = arguments
        process.environment = environment
        process.standardOutput = output
        try process.run()
        return await Task.detached {
            let text = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            process.waitUntilExit()
            return (text, process.terminationStatus)
        }.value
    }

    /// The process ids of the stand-ins that ran.
    var ids: [pid_t] {
        read("seen").split(separator: "\n").compactMap { pid_t($0.split(separator: " ")[1]) }
    }

    deinit { try? FileManager.default.removeItem(at: home) }
}

@MainActor
private func reaches(_ pet: Supervisor, _ wanted: PetState) async -> Bool {
    for _ in 0..<150 where pet.state != wanted { try? await Task.sleep(for: .milliseconds(100)) }
    if pet.state != wanted { Issue.record("state is \(pet.state), not \(wanted)") }
    return pet.state == wanted
}

@MainActor
private func problem(of pet: Supervisor) async -> String {
    for _ in 0..<150 {
        if case .problem(let why) = pet.state { return why }
        try? await Task.sleep(for: .milliseconds(100))
    }
    return "no problem, but \(pet.state)"
}

@MainActor
struct PetControlTests {
    @Test func stopsThePetBeforeTheRobot() async throws {
        let stage = try Stage()
        let pet = stage.supervisor()
        #expect(pet.start(.taiwanese) == nil)
        #expect(await reaches(pet, .ready(.taiwanese)))
        pet.stop()
        #expect(await reaches(pet, .stopped))
        #expect(stage.read("events") == "robot starts\npet starts\npet stops\nrobot stops\n")
    }

    @Test(arguments: [
        (Version.taiwanese, "brain= settings=HOME/taiwanese/pet.json"),
        (.qwen, "brain= settings="),
        (.apple, "brain=apple settings="),
    ])
    func eachVersionGetsItsOwnSettings(version: Version, expected: String) async throws {
        let stage = try Stage()
        let pet = stage.supervisor()
        pet.start(version)
        #expect(await reaches(pet, .ready(version)))
        let line = stage.read("seen").split(separator: "\n").last.map(String.init) ?? ""
        #expect(line.hasSuffix(" " + expected.replacingOccurrences(of: "HOME", with: stage.home.path)))
        pet.stop()
        #expect(await reaches(pet, .stopped))
    }

    @Test func refusesASecondStart() async throws {
        let stage = try Stage()
        let pet = stage.supervisor()
        pet.start(.qwen)
        #expect(await reaches(pet, .ready(.qwen)))
        #expect(pet.start(.apple) == "the pet is already running: ready qwen")
        pet.stop()
        #expect(await reaches(pet, .stopped))
        #expect(stage.ids.count == 2)
    }

    @Test func startsNothingWithoutPermission() async throws {
        let stage = try Stage()
        let pet = stage.supervisor(missing: "no camera")
        pet.start(.qwen)
        #expect(await problem(of: pet) == "no camera")
        #expect(stage.read("events") == "")
    }

    @Test func startsNothingWithoutTheRobot() async throws {
        let stage = try Stage(robot: false)
        let pet = stage.supervisor()
        pet.start(.qwen)
        #expect(await problem(of: pet).contains("robot was not found"))
        #expect(stage.read("events") == "")
    }

    @Test func startsNothingWhenAnotherPetHoldsThePort() async throws {
        let stage = try Stage()
        let other = Process()
        other.executableURL = URL(fileURLWithPath: "/usr/bin/nc")
        other.arguments = ["-lk", "127.0.0.1", "\(stage.port + 1)"]
        try other.run()
        defer { other.terminate() }
        try await Task.sleep(for: .milliseconds(500))
        let pet = stage.supervisor()
        pet.start(.qwen)
        #expect(await problem(of: pet).contains("port \(stage.port + 1) is already in use"))
        #expect(stage.read("events") == "")
    }

    @Test func reportsWhyThePetRefusedAndPutsTheRobotToSleep() async throws {
        let stage = try Stage()
        try stage.write("pet-says", "ERROR Cannot start: No microphone.\nERROR Cannot start: No camera.\n")
        let pet = stage.supervisor()
        pet.start(.qwen)
        #expect(await problem(of: pet) == "No microphone. No camera.")
        #expect(stage.read("events").hasSuffix("robot stops\n"))
    }

    @Test func reportsARobotThatStopsByItself() async throws {
        let stage = try Stage()
        try stage.write("robot-says", "boom\n")
        let pet = stage.supervisor()
        pet.start(.qwen)
        #expect(await problem(of: pet).contains("robot software stopped by itself"))
        #expect(!stage.read("events").contains("pet starts"))
    }

    @Test func stopsDuringStartup() async throws {
        let stage = try Stage()
        try stage.write("pet-says", "still loading\n")
        try stage.write("pet-stays")
        let pet = stage.supervisor()
        pet.start(.qwen)
        for _ in 0..<100 where !stage.read("events").contains("pet starts") {
            try await Task.sleep(for: .milliseconds(100))
        }
        #expect(pet.state == .starting(.qwen))
        pet.stop()
        #expect(await reaches(pet, .stopped))
        #expect(stage.read("events").hasSuffix("pet stops\nrobot stops\n"))
    }

    @Test func stopsEverythingWhenTheAppIsGone() async throws {
        let stage = try Stage()
        // This shell stands for the app: the script must notice that it was killed.
        let app = Process()
        app.executableURL = URL(fileURLWithPath: "/bin/bash")
        let script = package.appendingPathComponent("run-pet.sh").path
        app.arguments = ["-c", "'\(script)' qwen >/dev/null & wait"]
        app.environment = stage.environment
        try app.run()
        // Without this, a failure would leave the script and its children running.
        defer { stage.ids.forEach { kill($0, SIGTERM) } }
        for _ in 0..<100 where !stage.read("events").contains("pet starts") {
            try await Task.sleep(for: .milliseconds(100))
        }
        #expect(stage.ids.count == 2)
        kill(app.processIdentifier, SIGKILL)
        for _ in 0..<100 where !stage.read("events").contains("robot stops") {
            try await Task.sleep(for: .milliseconds(100))
        }
        #expect(stage.read("events").hasSuffix("pet stops\nrobot stops\n"))
    }

    @Test func theCommandStartsReportsAndStops() async throws {
        let stage = try Stage()
        let pet = stage.supervisor()
        #expect(try await stage.command("status") == ("stopped\n", 0))
        let server = try ControlServer(path: stage.home.path + "/control.sock") { pet.answer($0) }
        defer { _ = server }

        let started = try await stage.command("start", "taiwanese")
        #expect(started.output.hasSuffix("ready taiwanese\n"))
        #expect(started.status == 0)
        #expect(try await stage.command("status") == ("ready taiwanese\n", 0))

        let again = try await stage.command("start", "qwen")
        #expect(again == ("problem: the pet is already running: ready taiwanese\n", 1))

        let stopped = try await stage.command("stop")
        #expect(stopped.output.hasSuffix("stopped\n"))
        #expect(stopped.status == 0)
        #expect(stage.read("events").hasSuffix("robot stops\n"))
    }

    @Test func theCommandReportsAProblem() async throws {
        let stage = try Stage(robot: false)
        let pet = stage.supervisor()
        let server = try ControlServer(path: stage.home.path + "/control.sock") { pet.answer($0) }
        defer { _ = server }
        let started = try await stage.command("start", "qwen")
        #expect(started.output.contains("problem: the robot was not found"))
        #expect(started.status == 1)
        let unknown = try await stage.command("start", "klingon")
        #expect(unknown.output.contains("no version called 'klingon'"))
        #expect(unknown.status == 1)
    }

    @Test func onlyThisUserAndOneAppHoldTheSocket() throws {
        let stage = try Stage()
        let path = stage.home.path + "/control.sock"
        let server = try ControlServer(path: path) { $0 }
        defer { _ = server }
        let mode = try FileManager.default.attributesOfItem(atPath: path)[.posixPermissions] as? Int
        #expect(mode == 0o600)
        #expect(throws: ControlServer.Failure.alreadyRunning) { try ControlServer(path: path) { $0 } }
    }

    @Test func replacesASocketLeftByACrash() throws {
        let stage = try Stage()
        let path = stage.home.path + "/control.sock"
        try stage.write("control.sock")
        #expect(throws: Never.self) { _ = try ControlServer(path: path) { $0 } }
    }
}
