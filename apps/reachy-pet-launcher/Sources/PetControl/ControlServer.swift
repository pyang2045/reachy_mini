import Foundation

/// Answers one-line commands on a Unix socket, which only this Mac user can reach.
///
/// Commands: `status`, `stop` and `start <version>`. Each connection gets one line back.
public final class ControlServer: Sendable {
    public enum Failure: Error, Equatable {
        case alreadyRunning
        case system(String)
    }

    private let listener: Int32

    /// Fails with `alreadyRunning` when another app answers on this path.
    public init(path: String, answer: @escaping @MainActor @Sendable (String) -> String) throws {
        if let other = try? Self.connected(path, Darwin.connect) {
            close(other)
            throw Failure.alreadyRunning
        }
        unlink(path) // left over from an app that did not quit cleanly
        listener = try Self.connected(path, Darwin.bind)
        guard chmod(path, 0o600) == 0, listen(listener, 8) == 0 else {
            throw Failure.system(String(cString: strerror(errno)))
        }
        // A client that leaves early must not end the app. Accepted sockets inherit this;
        // macOS refuses to set it on a socket whose other end has already closed.
        var on: Int32 = 1
        setsockopt(listener, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
        let listener = listener
        Thread.detachNewThread {
            while case let client = accept(listener, nil, nil), client >= 0 {
                Self.serve(client, answer)
            }
        }
    }

    private static func connected(
        _ path: String,
        _ attach: (Int32, UnsafePointer<sockaddr>, socklen_t) -> Int32
    ) throws -> Int32 {
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: address.sun_path) else {
            throw Failure.system("the socket path is too long")
        }
        withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: bytes) }
        let descriptor = socket(AF_UNIX, SOCK_STREAM, 0)
        // The pet must not inherit the socket, or it would hold the path after the app is gone.
        _ = fcntl(descriptor, F_SETFD, FD_CLOEXEC)
        let result = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                attach(descriptor, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard result == 0 else {
            let why = String(cString: strerror(errno))
            close(descriptor)
            throw Failure.system(why)
        }
        return descriptor
    }

    private static func serve(_ client: Int32, _ answer: @escaping @MainActor @Sendable (String) -> String) {
        defer { close(client) }
        // A client that says nothing must not block the app.
        var limit = timeval(tv_sec: 2, tv_usec: 0)
        setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &limit, socklen_t(MemoryLayout<timeval>.size))
        var line = [UInt8]()
        var byte: UInt8 = 0
        while line.count < 200, read(client, &byte, 1) == 1, byte != 0x0A { line.append(byte) }
        let command = String(decoding: line, as: UTF8.self)
        let reply = DispatchQueue.main.sync { MainActor.assumeIsolated { answer(command) } } + "\n"
        _ = reply.withCString { write(client, $0, strlen($0)) }
    }
}

extension Supervisor {
    public func answer(_ command: String) -> String {
        let words = command.split(separator: " ").map(String.init)
        switch words.first {
        case "status" where words.count == 1:
            return "\(state)"
        case "stop" where words.count == 1:
            stop()
            return "ok"
        case "start" where words.count == 2:
            guard let version = Version(rawValue: words[1]) else {
                let known = Version.allCases.map(\.rawValue).joined(separator: ", ")
                return "problem: there is no version called '\(words[1])'. Choose one of: \(known)."
            }
            return start(version).map { "problem: \($0)" } ?? "ok"
        default:
            return "problem: unknown command '\(command)'."
        }
    }
}
