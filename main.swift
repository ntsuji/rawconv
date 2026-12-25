import CoreImage
import CoreImage.CIFilterBuiltins
import Foundation

enum PipelineType {
    case appleTone
    case appleRaw
    case original

    var output: Bool {
        switch self {
        case .appleTone: false
        case .appleRaw: false
        case .original: true
        }
    }
}

struct ExposureCompensationParameters {
    var baselineExposure: Double
    var exposure: Double
}

struct GamutClipParameters {
    var maxDistance: Double
}

struct ToeParameters {
    var exponentC: Double
}

struct KneeParameters {
    var knee: Double
    var xMax: Double
}

let extendedDynamicRangeAmount = Float(2)  // 0..2
let minValidValue = 0.001
let gray = 0.18
let binCount = 2048  // max

let context = CIContext(options: [
    .workingColorSpace: CGColorSpace(
        name: CGColorSpace.extendedLinearDisplayP3
    )!,
    .workingFormat: CIFormat.RGBAf,
])
let displayP3 = CGColorSpace(name: CGColorSpace.displayP3)!

func getOutputFileURL(inputFileURL: URL, pipeline: PipelineType) -> URL {
    var outputFileURL = inputFileURL.deletingPathExtension()
    let fileName = outputFileURL.lastPathComponent
    outputFileURL = outputFileURL.deletingLastPathComponent()
    switch pipeline {
    case .appleTone:
        outputFileURL = outputFileURL.appending(
            component: "\(fileName)_appleTone"
        )
    case .appleRaw:
        outputFileURL = outputFileURL.appending(
            component: "\(fileName)_appleRaw"
        )
    case .original:
        outputFileURL = outputFileURL.appending(
            component: fileName
        )
    }
    outputFileURL = outputFileURL.appendingPathExtension("heic")
    return outputFileURL
}

@concurrent
func writeHEIF10(
    inputFileURL: URL,
    sdrImage: CIImage,
    hdrImage: CIImage,
    pipeline: PipelineType
) async throws {
    let outputFileURL = getOutputFileURL(
        inputFileURL: inputFileURL,
        pipeline: pipeline
    )
    try context.writeHEIF10Representation(
        of: sdrImage,
        to: outputFileURL,
        colorSpace: displayP3,
        options: [.hdrImage: hdrImage, .hdrGainMapAsRGB: true]
    )
}

let exposureCompensationKernel: CIColorKernel = {
    let kernelString: String = """
        kernel vec4 extract(const __sample s, const float compensation) {
            return vec4(s.rgb * compensation, 1.0);
        }
        """
    return CIColorKernel(source: kernelString)!
}()

func exposureCompensation(
    image: CIImage,
    parameters: ExposureCompensationParameters
) -> CIImage {
    let compensation = exp2(parameters.baselineExposure + parameters.exposure)
    return exposureCompensationKernel.apply(
        extent: image.extent,
        arguments: [image, compensation]
    )!
}

let distanceKernel: CIColorKernel = {
    let kernelString: String = """
        float getDistance(const vec3 pixel) {
            const float minValidValue = 0.001;

            const float pixelMax = max(pixel.r, max(pixel.g, pixel.b));
            const float pixelMin = min(pixel.r, min(pixel.g, pixel.b));
            const float safeDenominator = max(minValidValue, pixelMax);
            const float distance = (pixelMax - pixelMin) / safeDenominator;
            return distance * step(minValidValue, pixelMax);
        }

        kernel vec4 extract(const __sample s) {
            const float distance = getDistance(s.rgb);
            const float normalizedDistance = min(distance * 0.5, 1.0);
            return vec4(normalizedDistance, 0.0, 0.0, 1.0);
        }
        """
    return CIColorKernel(source: kernelString)!
}()

func getTotal(bitmap: [SIMD4<Float>]) -> Double {
    var total = 0.0
    for pixel in bitmap {
        total += Double(pixel.x)
    }
    return total
}

func getPercentileIndex(
    bitmap: [SIMD4<Float>],
    total: Double,
    percentile: Double
) -> Int {
    let percentileNormalized = percentile * total
    var sum = 0.0
    var index = 0
    for i in bitmap.indices {
        sum += Double(bitmap[i].x)
        if percentileNormalized <= sum {
            index = i
            break
        }
    }
    return index
}

func getGamutClipParameters(image: CIImage) -> GamutClipParameters {
    let distanceImage = distanceKernel.apply(
        extent: image.extent,
        arguments: [image]
    )!
    let filter = CIFilter.areaHistogram()
    filter.inputImage = distanceImage
    filter.extent = distanceImage.extent
    filter.scale = 1
    filter.count = binCount
    let outputImage = filter.outputImage!

    var bitmap = [SIMD4<Float>](repeating: .zero, count: binCount)
    context.render(
        outputImage,
        toBitmap: &bitmap,
        rowBytes: MemoryLayout<SIMD4<Float>>.stride * binCount,
        bounds: outputImage.extent,
        format: .RGBAf,
        colorSpace: nil
    )
    let total = getTotal(bitmap: bitmap)
    let maxPercentile = 1 - minValidValue
    let iPercentile = getPercentileIndex(
        bitmap: bitmap,
        total: total,
        percentile: maxPercentile
    )

    let maxDistance = 2 * Double(iPercentile) / Double(bitmap.indices.last!)
    return GamutClipParameters(maxDistance: maxDistance)
}

let gamutClipKernel: CIColorKernel = {
    let kernelString: String = """
        vec3 gamutClip(const vec3 pixel, const float margin) {
            const float epsilon = 1e-6;

            const float pixelMax = max(pixel.r, max(pixel.g, pixel.b));
            const float safePixelMax = max(0.0, pixelMax);
            const float safeDenominator = max(epsilon, safePixelMax);
            const vec3 distance = (safePixelMax - pixel) / safeDenominator;

            const float limit = 1.0 - margin;
            const vec3 baseDistance = min(distance, limit);
            const vec3 excess = max(distance - limit, 0.0);
            const vec3 weight = excess / max(excess + margin, epsilon);
            const vec3 compressedDistance = baseDistance + margin * weight;
            return safePixelMax * max(1.0 - compressedDistance, 0.0);
        }

        kernel vec4 extract(const __sample s, const float margin) {
            const vec3 result = gamutClip(s.rgb, margin);
            return vec4(result, 1.0);
        }
        """
    return CIColorKernel(source: kernelString)!
}()

func gamutClip(image: CIImage, parameters: GamutClipParameters) -> CIImage {
    var margin = 0.0
    let maxExcess = parameters.maxDistance - 1
    if minValidValue < maxExcess {
        margin =
            sqrt(minValidValue * minValidValue + minValidValue * maxExcess)
            + minValidValue
    }
    return gamutClipKernel.apply(
        extent: image.extent,
        arguments: [image, margin]
    )!
}

let maxKernel: CIColorKernel = {
    let kernelString: String = """
        kernel vec4 extract(const __sample s) {
            const float pixelMax = max(s.r, max(s.g, s.b));
            return vec4(pixelMax, 0.0, 0.0, 1.0);
        }
        """
    return CIColorKernel(source: kernelString)!
}()

func getBinRatio(bin: SIMD4<Float>, total: Double) -> Double {
    return Double(bin.x) / total
}

func getToeParameters(image: CIImage) -> ToeParameters {
    let midShadowMin = gray * exp2(-3)
    let midShadowMax = gray * exp2(-1)

    let filter = CIFilter.areaLogarithmicHistogram()
    filter.inputImage = image
    filter.extent = image.extent
    filter.scale = 1
    filter.count = binCount
    let minStop = log2(midShadowMin)
    let maxStop = log2(midShadowMax)
    filter.minimumStop = Float(minStop)
    filter.maximumStop = Float(maxStop)
    let outputImage = filter.outputImage!

    var bitmap = [SIMD4<Float>](repeating: .zero, count: binCount)
    context.render(
        outputImage,
        toBitmap: &bitmap,
        rowBytes: MemoryLayout<SIMD4<Float>>.stride * binCount,
        bounds: outputImage.extent,
        format: .RGBAf,
        colorSpace: nil
    )
    let total = getTotal(bitmap: bitmap)
    let lessThanMin = getBinRatio(bin: bitmap.first!, total: total)
    let moreThanMax = getBinRatio(bin: bitmap.last!, total: total)

    let lessThanMax = 1 - moreThanMax
    let midShadowRatio = lessThanMax - lessThanMin
    let moreThanMin = 1 - lessThanMin
    let exponentC = 1 + midShadowRatio * moreThanMin  // 1...2
    return ToeParameters(exponentC: exponentC)
}

let toeKernel: CIColorKernel = {
    let kernelString: String = """
        vec3 toneMap(
            const vec3 x,
            const float toe,
            const float inverseToe,
            const float exponentC
        ) {
            const float epsilon = 1e-6;

            const vec3 t = x * inverseToe;
            const vec3 safeT = max(t, epsilon);
            const vec3 tTerm = exponentC - (exponentC - 1.0) * t;
            const vec3 powTerm = pow(safeT, vec3(exponentC));
            const vec3 mapped = toe * powTerm * tTerm * step(epsilon, t);
            return mix(mapped, x, step(toe, x));
        }

        kernel vec4 extract(
            const __sample s,
            const float toe,
            const float inverseToe,
            const float exponentC
        ) {
            const vec3 result = toneMap(s.rgb, toe, inverseToe, exponentC);
            return vec4(result, 1.0);
        }
        """
    return CIColorKernel(source: kernelString)!
}()

func toneMapToe(image: CIImage, parameters: ToeParameters) -> CIImage {
    let toe = gray * exp2(-0)

    let inverseToe = 1 / toe
    return toeKernel.apply(
        extent: image.extent,
        arguments: [image, toe, inverseToe, parameters.exponentC]
    )!
}

func getValueFromIndex(i: Int, iMax: Int, maxStop: Double, minStop: Double)
    -> Double
{
    let iNormalized = Double(i) / Double(iMax)
    let estimatedStop = iNormalized * (maxStop - minStop) + minStop
    return exp2(estimatedStop)
}

func getKneeParameters(image: CIImage) -> KneeParameters {
    let stopLimit = 7  // +7 Stop == 128 > 10,000 nits
    let minX0 = gray * exp2(0)

    let filter = CIFilter.areaLogarithmicHistogram()
    filter.inputImage = image
    filter.extent = image.extent
    filter.scale = 1
    filter.count = binCount
    var bitmap = [SIMD4<Float>](repeating: .zero, count: binCount)

    let maxPercentile = 1 - minValidValue
    var sdrRatio = 0.0
    var xMax = exp2(Double(stopLimit))
    for stop in 0..<stopLimit {
        let minStop = Double(stop)
        let maxStop = minStop + 1
        filter.minimumStop = Float(minStop)
        filter.maximumStop = Float(maxStop)
        let outputImage = filter.outputImage!
        context.render(
            outputImage,
            toBitmap: &bitmap,
            rowBytes: MemoryLayout<SIMD4<Float>>.stride * binCount,
            bounds: outputImage.extent,
            format: .RGBAf,
            colorSpace: nil
        )
        let total = getTotal(bitmap: bitmap)

        if stop == 0 {
            sdrRatio = getBinRatio(bin: bitmap.first!, total: total)
        }

        let iPercentile = getPercentileIndex(
            bitmap: bitmap,
            total: total,
            percentile: maxPercentile
        )
        let iMax = bitmap.indices.last!
        if iPercentile < iMax {
            xMax = getValueFromIndex(
                i: iPercentile,
                iMax: iMax,
                maxStop: maxStop,
                minStop: minStop
            )
            break
        }
    }

    let minKnee = minX0 + (1 - minX0) / 3
    let knee = max(minKnee, sdrRatio)
    return KneeParameters(knee: knee, xMax: xMax)
}

let kneeKernel: CIColorKernel = {
    let kernelString: String = """
        vec3 interImage(
            const vec3 pixel, const float x0, const float xRange
        ) {
            const float epsilon = 1e-6;

            const float pixelMax = max(pixel.r, max(pixel.g, pixel.b));
            const float excess = max(0.0, pixelMax - x0);
            const float weight = excess / (excess + xRange);
            const vec3 diff = pixel - vec3(pixelMax);
            const vec3 gain = 1.0 + weight * (diff / max(epsilon, pixelMax));
            return pixel * gain;
        }

        vec3 toneMap(
            const vec3 pixel,
            const float c0,
            const float c1,
            const float c2,
            const float c3,
            const float x0,
            const float inverseWidth,
            const float a,
            const float b
        ) {
            const vec3 x = max(pixel, x0);
            const vec3 t = (x - x0) * inverseWidth;
            const vec3 yHermite = ((c3 * t + c2) * t + c1) * t + c0;
            const vec3 mixHermite = mix(pixel, yHermite, step(x0, pixel));
            const vec3 yLog = a * log2(x) + b;
            return mix(mixHermite, yLog, step(1.0, pixel));
        }

        kernel vec4 extract(
            const __sample s,
            const float xRange,
            const float c0,
            const float c1,
            const float c2,
            const float c3,
            const float x0,
            const float inverseWidth,
            const float a,
            const float b
        ) {
            const vec3 saturated = interImage(s.rgb, x0, xRange);
            const vec3 result = toneMap(
                saturated, c0, c1, c2, c3, x0, inverseWidth, a, b
            );
            return vec4(min(result, 1.0), 1.0);
        }
        """
    return CIColorKernel(source: kernelString)!
}()

func toneMapKnee(image: CIImage, parameters: KneeParameters) -> CIImage {
    let knee = parameters.knee
    let xMax = parameters.xMax
    if 1 - minValidValue <= knee || xMax <= 1 + minValidValue { return image }

    let log2Knee = log2(knee)
    let a = (1 - knee) / (log2(xMax) - log2Knee)
    let b = knee - a * log2Knee

    let y2 = b
    let m2 = a / log(2)
    let denominator = 1 - m2

    let x0 = (3 * y2 - 1 - 2 * m2) / (2 * denominator)
    let width = 1 - x0

    let y0 = x0
    let d0 = width
    let d2 = m2 * width

    let c0 = y0
    let c1 = d0
    let c2 = -3 * y0 + 3 * y2 - 2 * d0 - d2
    let c3 = 2 * y0 - 2 * y2 + d0 + d2

    return kneeKernel.apply(
        extent: image.extent,
        arguments: [image, xMax - x0, c0, c1, c2, c3, x0, 1 / width, a, b]
    )!
}

func convertRaw(inputFilePath: String) async throws {
    defer { context.clearCaches() }

    let inputFileURL = URL(filePath: inputFilePath)
    print(inputFileURL.lastPathComponent)
    print()

    guard let rawFilter = CIRAWFilter(imageURL: inputFileURL),
        rawFilter.outputImage != nil
    else { return }
    let supportedDecoderVersions = rawFilter.supportedDecoderVersions
    if supportedDecoderVersions.contains(.version8DNG) {
        rawFilter.decoderVersion = .version8DNG
    } else if supportedDecoderVersions.contains(.version8) {
        rawFilter.decoderVersion = .version8
    }

    // print("supportedDecoderVersions: \(supportedDecoderVersions)")
    print("nativeSize: \(rawFilter.nativeSize)")

    let baselineExposure = Double(rawFilter.baselineExposure)
    print("baselineExposure: \(rawFilter.baselineExposure)")
    print("boostAmount: \(rawFilter.boostAmount)")
    print("boostShadowAmount: \(rawFilter.boostShadowAmount)")
    if rawFilter.isColorNoiseReductionSupported {
        rawFilter.colorNoiseReductionAmount = 0  // 0...1
        print(
            "colorNoiseReductionAmount: \(rawFilter.colorNoiseReductionAmount)"
        )
    }
    if rawFilter.isContrastSupported {
        rawFilter.contrastAmount = 0  // 0...1
        print("contrastAmount: \(rawFilter.contrastAmount)")
    }
    print("decoderVersion: \(rawFilter.decoderVersion.rawValue)")
    if rawFilter.isDetailSupported {
        rawFilter.detailAmount = 0  // 0...3
        print("detailAmount: \(rawFilter.detailAmount)")
    }
    rawFilter.exposure = 0
    print("exposure: \(rawFilter.exposure)")
    rawFilter.extendedDynamicRangeAmount = extendedDynamicRangeAmount
    print("extendedDynamicRangeAmount: \(rawFilter.extendedDynamicRangeAmount)")
    rawFilter.isDraftModeEnabled = false
    print("isDraftModeEnabled: \(rawFilter.isDraftModeEnabled)")
    rawFilter.isGamutMappingEnabled = true
    print("isGamutMappingEnabled: \(rawFilter.isGamutMappingEnabled)")
    if rawFilter.isLensCorrectionSupported {
        rawFilter.isLensCorrectionEnabled = true
        print("isLensCorrectionEnabled: \(rawFilter.isLensCorrectionEnabled)")
    }
    print("linearSpaceFilter: \(rawFilter.linearSpaceFilter as Any)")
    if rawFilter.isLocalToneMapSupported {
        rawFilter.localToneMapAmount = 0  // 0...1
        print("localToneMapAmount: \(rawFilter.localToneMapAmount)")
    }
    if rawFilter.isLuminanceNoiseReductionSupported {
        rawFilter.luminanceNoiseReductionAmount = 0  // 0...1
        print(
            "luminanceNoiseReductionAmount: \(rawFilter.luminanceNoiseReductionAmount)"
        )
    }
    if rawFilter.isMoireReductionSupported {
        rawFilter.moireReductionAmount = 0  // 0...1
        print("moireReductionAmount: \(rawFilter.moireReductionAmount)")
    }
    print("neutralChromaticity: \(rawFilter.neutralChromaticity)")
    print("neutralLocation: \(rawFilter.neutralLocation)")
    print("neutralTemperature: \(rawFilter.neutralTemperature)")
    print("neutralTint: \(rawFilter.neutralTint)")
    print("orientation: \(rawFilter.orientation)")
    #if false
        print("portraitEffectsMatte: \(rawFilter.portraitEffectsMatte as Any)")
        print("previewImage: \(rawFilter.previewImage as Any)")
        print("properties: \(rawFilter.properties)")
    #endif
    rawFilter.scaleFactor = 1
    print("scaleFactor: \(rawFilter.scaleFactor)")
    #if false
        print(
            "semanticSegmentationGlassesMatte: \(rawFilter.semanticSegmentationGlassesMatte as Any)"
        )
        print(
            "semanticSegmentationHairMatte: \(rawFilter.semanticSegmentationHairMatte as Any)"
        )
        print(
            "semanticSegmentationSkinMatte: \(rawFilter.semanticSegmentationSkinMatte as Any)"
        )
        print(
            "semanticSegmentationSkyMatte: \(rawFilter.semanticSegmentationSkyMatte as Any)"
        )
        print(
            "semanticSegmentationTeethMatte: \(rawFilter.semanticSegmentationTeethMatte as Any)"
        )
    #endif
    print("shadowBias: \(rawFilter.shadowBias)")
    if rawFilter.isSharpnessSupported {
        rawFilter.sharpnessAmount = 0  // 0...1
        print("sharpnessAmount: \(rawFilter.sharpnessAmount)")
    }

    if rawFilter.isDespeckleSupported {
        rawFilter.despeckleAmount = 0  // 0...1
        print("despeckleAmount: \(rawFilter.despeckleAmount)")
    }
    if rawFilter.isHighlightRecoverySupported {
        rawFilter.isHighlightRecoveryEnabled = true
        print(
            "isHighlightRecoveryEnabled: \(rawFilter.isHighlightRecoveryEnabled)"
        )
    }
    print()

    try await withThrowingTaskGroup(of: Void.self) { group in
        if PipelineType.appleTone.output {
            let hdrImage = rawFilter.outputImage!
            rawFilter.extendedDynamicRangeAmount = 0
            let sdrImage = rawFilter.outputImage!
            group.addTask {
                try await writeHEIF10(
                    inputFileURL: inputFileURL,
                    sdrImage: sdrImage,
                    hdrImage: hdrImage,
                    pipeline: .appleTone
                )
            }
        }

        rawFilter.boostAmount = 0  // 0...1
        rawFilter.boostShadowAmount = 0  // 0...2
        rawFilter.shadowBias = 0
        if PipelineType.appleRaw.output {
            rawFilter.extendedDynamicRangeAmount = extendedDynamicRangeAmount
            let hdrImage = rawFilter.outputImage!
            rawFilter.extendedDynamicRangeAmount = 0
            let sdrImage = rawFilter.outputImage!
            group.addTask {
                try await writeHEIF10(
                    inputFileURL: inputFileURL,
                    sdrImage: sdrImage,
                    hdrImage: hdrImage,
                    pipeline: .appleRaw
                )
            }
        }

        rawFilter.baselineExposure = 0
        rawFilter.isGamutMappingEnabled = false
        if PipelineType.original.output {
            rawFilter.extendedDynamicRangeAmount = extendedDynamicRangeAmount
            let rawHdrImage = rawFilter.outputImage!
            let exposureCompensationParameters = ExposureCompensationParameters(
                baselineExposure: baselineExposure,
                exposure: 0.0
            )
            print(
                "baselineExposure: \(exposureCompensationParameters.baselineExposure), exposure: \(exposureCompensationParameters.exposure)"
            )
            let compensatedHdrImage = exposureCompensation(
                image: rawHdrImage,
                parameters: exposureCompensationParameters
            )
            let gamutClipParameters = getGamutClipParameters(
                image: compensatedHdrImage
            )
            print("maxDistance: \(gamutClipParameters.maxDistance)")
            let clampedHdrImage = gamutClip(
                image: compensatedHdrImage,
                parameters: gamutClipParameters
            )
            let maxImage = maxKernel.apply(
                extent: clampedHdrImage.extent,
                arguments: [clampedHdrImage]
            )!
            let toeParameters = getToeParameters(image: maxImage)
            print("exponentC: \(toeParameters.exponentC)")
            let hdrImage = toneMapToe(
                image: clampedHdrImage,
                parameters: toeParameters
            )
            let kneeParameters = getKneeParameters(image: maxImage)
            print("knee: \(kneeParameters.knee), xMax: \(kneeParameters.xMax)")
            let sdrImage = toneMapKnee(
                image: hdrImage,
                parameters: kneeParameters
            )
            print()
            group.addTask {
                try await writeHEIF10(
                    inputFileURL: inputFileURL,
                    sdrImage: sdrImage,
                    hdrImage: hdrImage,
                    pipeline: .original
                )
            }
        }

        try await group.waitForAll()
    }
}

for inputFilePath in CommandLine.arguments.dropFirst() {
    let start = Date()
    try! await convertRaw(inputFilePath: inputFilePath)
    let elapsed = Date().timeIntervalSince(start)
    print("elapsed time in seconds: \(elapsed)")
    print()
}
