// Turn the frames saved by record.mjs into an H.264 .mp4.
//
//   swiftc -O -swift-version 5 demo/video/encode.swift -o /tmp/encode
//   /tmp/encode <frames>/manifest.json out.mp4 [megabits per second, default 8]
//
// Each frame is shown from its own capture time until the next one, so the
// video plays at the speed the page ran.

import AVFoundation
import CoreGraphics
import Foundation
import ImageIO

struct Frame: Decodable { let file: String; let t: Double }
struct Manifest: Decodable { let end: Double; let frames: [Frame] }

let arguments = CommandLine.arguments
guard arguments.count == 3 || arguments.count == 4 else {
    FileHandle.standardError.write("usage: encode manifest.json out.mp4 [mbps]\n".data(using: .utf8)!)
    exit(2)
}
let megabits = arguments.count == 4 ? Double(arguments[3]) ?? 8 : 8
let manifestURL = URL(fileURLWithPath: arguments[1])
let folder = manifestURL.deletingLastPathComponent()
let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))

func load(_ name: String) -> CGImage {
    let source = CGImageSourceCreateWithURL(folder.appendingPathComponent(name) as CFURL, nil)!
    return CGImageSourceCreateImageAtIndex(source, 0, nil)!
}

let first = load(manifest.frames[0].file)
let width = first.width, height = first.height
let outURL = URL(fileURLWithPath: arguments[2])
try? FileManager.default.removeItem(at: outURL)

let writer = try AVAssetWriter(outputURL: outURL, fileType: .mp4)
let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: width,
    AVVideoHeightKey: height,
    AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: Int(megabits * 1_000_000),
        AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
    ],
])
input.expectsMediaDataInRealTime = false
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
    kCVPixelBufferWidthKey as String: width,
    kCVPixelBufferHeightKey as String: height,
])
writer.add(input)
guard writer.startWriting() else { fatalError("\(String(describing: writer.error))") }
writer.startSession(atSourceTime: .zero)

func time(_ milliseconds: Double) -> CMTime {
    CMTime(value: CMTimeValue(milliseconds), timescale: 1000)
}

var lastTime = -1.0
for frame in manifest.frames where frame.t > lastTime {
    lastTime = frame.t
    while !input.isReadyForMoreMediaData { usleep(2000) }
    var made: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &made)
    let buffer = made!
    CVPixelBufferLockBaseAddress(buffer, [])
    let context = CGContext(
        data: CVPixelBufferGetBaseAddress(buffer), width: width, height: height,
        bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue)!
    context.draw(load(frame.file), in: CGRect(x: 0, y: 0, width: width, height: height))
    CVPixelBufferUnlockBaseAddress(buffer, [])
    if !adaptor.append(buffer, withPresentationTime: time(frame.t)) {
        fatalError("append failed: \(String(describing: writer.error))")
    }
}

input.markAsFinished()
writer.endSession(atSourceTime: time(max(manifest.end, lastTime + 100)))
let done = DispatchSemaphore(value: 0)
writer.finishWriting { done.signal() }
done.wait()
if writer.status != .completed { fatalError("\(String(describing: writer.error))") }
print("wrote \(outURL.path): \(width)x\(height), \(manifest.frames.count) frames, \(manifest.end / 1000) s")
