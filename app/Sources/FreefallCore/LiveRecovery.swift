/// Only retry while the same Live request is active. A socket opening
/// doesn't reset the budget until the brain confirms Live is ready.
public struct LiveRecovery {
    private var attempts = 0
    private var revision = 0
    public init() {}

    public mutating func reset() {
        attempts = 0
        invalidate()
    }

    public mutating func invalidate() { revision += 1 }

    public mutating func next() -> (revision: Int, delay: Double)? {
        guard attempts < 3 else { return nil }
        invalidate()
        attempts += 1
        return (revision, [0.5, 1, 2][attempts - 1])
    }

    public func current(_ ticket: Int) -> Bool { ticket == revision }
}
