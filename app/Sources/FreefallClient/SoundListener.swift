import AVFoundation
import SoundAnalysis

/// Runs only while a local Live cue is armed. The model sees the same mono
/// microphone PCM as speech recognition. No second tap or recording.
final class SoundListener: NSObject, SNResultsObserving {
    private let format = AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 1)!
    private let analyzer: SNAudioStreamAnalyzer
    private let output: (String, Double, Double) -> Void
    private var position: AVAudioFramePosition = 0

    init(output: @escaping (String, Double, Double) -> Void) throws {
        self.output = output
        analyzer = SNAudioStreamAnalyzer(format: format)
        super.init()
        let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
        request.windowDuration = CMTime(value: 1, timescale: 2)
        request.overlapFactor = 0.8
        try analyzer.add(request, withObserver: self)
    }

    func feed(_ pcm: Data) {
        let count = pcm.count / 2
        guard count > 0, let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)),
              let samples = buffer.floatChannelData?[0] else { return }
        buffer.frameLength = buffer.frameCapacity
        pcm.withUnsafeBytes { bytes in
            for i in 0..<count {
                samples[i] = Float(bytes.loadUnaligned(fromByteOffset: i * 2, as: Int16.self)) / 32768
            }
        }
        analyzer.analyze(buffer, atAudioFramePosition: position)
        position += AVAudioFramePosition(count)
    }

    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let r = result as? SNClassificationResult, let top = r.classifications.first,
              top.confidence >= 0.6 else { return }
        output(top.identifier, top.confidence, r.timeRange.start.seconds)
    }

    func request(_ request: SNRequest, didFailWithError error: Error) {
        output("failed", 0, 0)
    }
}
