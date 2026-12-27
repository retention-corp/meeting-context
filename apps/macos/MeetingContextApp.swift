import AppKit
import AVFoundation
import Foundation

enum UILang {
    case en
    case ko

    static let current: UILang = {
        if let raw = ProcessInfo.processInfo.environment["MEETING_CONTEXT_UI_LANG"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(), !raw.isEmpty {
            if raw.hasPrefix("ko") { return .ko }
            if raw.hasPrefix("en") { return .en }
        }
        if let preferred = Locale.preferredLanguages.first, preferred.lowercased().hasPrefix("ko") {
            return .ko
        }
        return .en
    }()
}

struct LanguageOption {
    let code: String
    let label: String
}

enum L10n {
    private static func t(_ en: String, _ ko: String) -> String {
        UILang.current == .ko ? ko : en
    }

    static let languageOptions: [LanguageOption] = [
        LanguageOption(code: "auto", label: t("Auto (Detect)", "자동 (감지)")),
        LanguageOption(code: "en", label: "English"),
        LanguageOption(code: "ko", label: "한국어"),
        LanguageOption(code: "ja", label: "日本語"),
        LanguageOption(code: "zh", label: "中文"),
        LanguageOption(code: "de", label: "Deutsch"),
        LanguageOption(code: "fr", label: "Français"),
        LanguageOption(code: "es", label: "Español"),
    ]

    static var menuShowWindow: String { t("Show Control Window", "컨트롤 창 보기") }
    static var menuQuitApp: String { t("Quit MeetingContext", "MeetingContext 종료") }

    static var statusChecking: String { t("Checking hardware...", "장치 연결 확인 중...") }
    static var statusOpenWindow: String { t("🎛️ Open Control Window", "🎛️ 컨트롤 창 열기") }
    static var statusStartMeeting: String { t("🔴 Start Meeting", "🔴 회의 시작") }
    static var statusCopyContext: String { t("📋 Copy Live Context", "📋 실시간 컨텍스트 복사") }
    static var statusOpenLatest: String { t("📄 Open Latest Transcript", "📄 최근 전사본 열기") }
    static var statusNoLatest: String { t("📄 No Latest Transcript", "📄 최근 전사본 없음") }
    static func statusResumePending(_ count: Int) -> String {
        t("🔄 Resume Pending Post-Processing (\(count))", "🔄 미완료 정본 전사 재개 (\(count)건)")
    }
    static var statusNoPending: String { t("✓ No Pending Post-Processing", "✓ 미완료 정본 전사 없음") }
    static var statusOpenFolder: String { t("📂 Open Recordings Folder", "📂 녹음 폴더 열기") }
    static var statusLaunchAtLogin: String { t("Launch at Login", "로그인 시 자동 실행") }
    static var statusQuit: String { t("Quit", "종료") }

    static func statusOpenLatestNamed(_ filename: String) -> String {
        t("📄 Open Latest (\(filename))", "📄 최근 전사본 열기 (\(filename))")
    }

    static var windowTitle: String {
        t("MeetingContext · Live Diarization & Agent Bus", "MeetingContext · 실시간 화자분리 & 에이전트 버스")
    }
    static var idleCheckinPrompt: String {
        t("Say your name once from your seat at the start to map speakers.", "시작 시 각자 자리에서 이름을 한 번씩 말해 주세요.")
    }
    static var idleConnectedHint: String {
        t("Say your name once from your seat at the start for automatic mapping.", "회의 시작 시 각자 자리에서 이름을 한 번씩 말하면 자동 매핑됩니다.")
    }
    static var disconnectedHint: String {
        t("Plug in XMOS USB-C next to the 3.5mm jack, or allow the default Mac mic.", "3.5mm 잭 옆 XMOS USB-C를 꽂거나 '기본 맥 마이크 허용'을 켜세요.")
    }

    static var startRecordingButton: String { t("🔴 Start Recording & Live Share", "🔴 회의 녹음 · 실시간 공유 시작") }
    static var stopFinalizeButton: String { t("⏹ Stop & Finalize", "⏹ 종료 및 정본 정리") }
    static var stopMeetingButton: String { t("⏹ Stop Meeting", "⏹ 회의 종료") }
    static var processingButton: String { t("⏳ Finalizing...", "⏳ 정리 완료 대기 중...") }

    static var labelMeeting: String { t("Meeting", "회의명") }
    static var placeholderMeeting: String { "meeting" }
    static var labelProject: String { t("Project", "프로젝트") }
    static var placeholderProject: String { t("Optional (e.g. clients/acme)", "선택 (예: clients/acme)") }
    static var labelLanguage: String { t("Language", "언어") }
    static var languageHint: String { t("Live & post-meeting STT", "실시간·정본 음성 인식 언어") }

    static var labelSpeakers: String { t("Speakers", "화자 수") }
    static var speakerSegAuto: String { t("Auto (Unlimited)", "자동 감지 (무제한)") }
    static var speakerSegFixed: String { t("Fixed", "인원 고정") }
    static var speakerUnlimited: String { t("Unlimited", "무제한") }

    static func speakerCount(_ count: Int) -> String {
        UILang.current == .ko ? "\(count)명" : (count == 1 ? "1 spk" : "\(count) spk")
    }

    static var speakerHintAuto: String {
        t("No speaker limit · auto-tracks 2–20+ speakers by voice & angle", "인원 수 제한 없음 · 2~20명+ 회의도 음성·각도로 자동 분리")
    }

    static func speakerHintFixed(_ count: Int) -> String {
        if UILang.current == .ko {
            return "정확히 \(count)명으로 클러스터 상한 고정 (1~30명 설정 가능)"
        }
        let unit = count == 1 ? "speaker" : "speakers"
        return "Pinned to exactly \(count) \(unit) (1–30 supported)"
    }

    static var checkLiveStt: String {
        t("Live captions, diarization & AI agent bus (Track 1)", "실시간 자막·화자분리 + AI 에이전트 공유 (Live Bus)")
    }
    static var checkAutoProcess: String {
        t("High-accuracy 6ch+DoA post-meeting pass (Track 2)", "종료 시 고정밀 6채널+DoA 정본 재정리 (트랙 2)")
    }
    static var checkAllowAnyMic: String {
        t("Allow default Mac mic when ReSpeaker is disconnected", "리스피커 미연결 시 기본 맥 마이크 사용 허용")
    }

    static var liveTranscriptHeader: String {
        t("Live speaker captions (shared with agents)", "실시간 화자별 자막 (에이전트 공유 중)")
    }
    static var liveTranscriptPlaceholder: String {
        t(
            "Start recording to see live speaker-attributed captions here and share them with connected AI agents.",
            "녹음을 시작하면 실시간 화자별 자막이 여기에 표시되고 연결된 AI 에이전트에 공유됩니다."
        )
    }

    static var btnCopyContext: String { t("📋 Copy Context", "📋 컨텍스트 복사") }
    static var btnLatest: String { t("📄 Latest", "📄 최근 전사본") }
    static var btnFolder: String { t("📂 Folder", "📂 녹음 폴더") }
    static var btnCheck: String { t("🔄 Check", "🔄 확인") }

    static var sttReady: String { t("Live STT ready", "라이브 STT 준비됨") }
    static var sttMissing: String { t("Live STT not installed", "라이브 STT 미설치") }

    static func statusConnected(fw: String, ch: Int, stt: String) -> String {
        t("🟢 ReSpeaker connected (v\(fw) · \(ch)ch · \(stt))", "🟢 리스피커 연결됨 (v\(fw) · \(ch)ch · \(stt))")
    }
    static func statusFallbackMic(stt: String) -> String {
        t("🟡 Default Mac mic mode (\(stt))", "🟡 기본 맥 마이크 모드 (\(stt))")
    }
    static func statusDisconnected(stt: String) -> String {
        t("⚪ ReSpeaker USB-C disconnected (\(stt))", "⚪ 리스피커 USB-C 미연결 (\(stt))")
    }

    static func statusSilentWarn(_ time: String) -> String {
        t("⚠️ Recording (\(time)) · Microphone silent!", "⚠️ 녹음 중 (\(time)) · 마이크 무음 경고!")
    }
    static var silentHint: String {
        t("Check System Settings > Privacy & Security > Microphone.", "시스템 설정 > 개인정보 보호 및 보안 > 마이크 권한을 확인하세요.")
    }
    static var clipTag: String { t(" · ⚠️Clip", " · ⚠️음량 큼") }
    static var lowDiskTag: String { t(" · ⚠️Low Disk", " · ⚠️디스크 부족") }
    static var captionsUnavailable: String { t("⚠️ Live captions unavailable · audio recording continues", "⚠️ 실시간 자막 중단 · 오디오 녹음 계속") }
    static var silenceTag: String { t(" · ⚠️Muted?", " · ⚠️무음 지속") }
    static func statusLive(time: String, doa: String, speakers: Int, clip: String, disk: String, silence: String) -> String {
        t(
            "🔴 Live · \(time) · DoA \(doa) · \(speakers) spk\(clip)\(disk)\(silence)",
            "🔴 라이브 중 · \(time) · 방향 \(doa) · 화자 \(speakers)명\(clip)\(disk)\(silence)"
        )
    }
    static func liveMetrics(rms: Double, doaRows: Int, turns: Int, segmentIndex: Int, sttDropped: Int) -> String {
        let partTag = segmentIndex > 1 ? (UILang.current == .ko ? " · 파트 \(segmentIndex)" : " · Part \(segmentIndex)") : ""
        let dropTag = sttDropped > 0 ? (UILang.current == .ko ? " · ⚠️자막지연 \(sttDropped)" : " · ⚠️STT drop \(sttDropped)") : ""
        if UILang.current == .ko {
            return String(format: "RMS %.4f · DoA %d프레임 · 라이브 발화 %d건 공유 중%@%@", rms, doaRows, turns, partTag, dropTag)
        }
        return String(format: "RMS %.4f · DoA %d frames · %d live turns shared%@%@", rms, doaRows, turns, partTag, dropTag)
    }
    static var notifyLowDiskTitle: String { t("Low Disk Space Warning", "디스크 용량 부족 경고") }
    static var notifySilenceTitle: String { t("Microphone Silence Detected", "마이크 무음 지속 감지") }
    static var notifySleepSealedBanner: String {
        t("💤 Mac slept · Recording safely sealed", "💤 맥북 절전으로 녹음을 안전하게 봉인했습니다")
    }
    static var notifySleepSealedDetail: String {
        t("Audio was saved before sleep. Pending transcript resumes automatically on wake.", "절전 직전 오디오를 안전 저장했습니다. 깨어난 뒤 미완료 정본 전사가 자동 재개됩니다.")
    }
    static func notifyAutoResumingPending(_ count: Int) -> String {
        t("Auto-resuming \(count) pending transcript(s) saved before sleep.", "절전·중단 전 저장된 미완료 정본 전사 \(count)건을 자동으로 이어서 처리합니다.")
    }
    static var notifyResumingTitle: String { t("Resuming Pending Transcripts", "미완료 정본 전사 재개") }
    static var notifyResumeDoneTitle: String { t("Pending Transcripts Ready", "미완료 정본 전사 완료") }
    static var quitRecordingTitle: String { t("Recording in Progress", "녹음이 진행 중입니다") }
    static var quitRecordingBody: String {
        t("Stop and safely seal the current audio before quitting? Post-processing will resume next launch.", "종료 전 현재 녹음을 안전하게 봉인할까요? 정본 전사는 다음 실행 시 자동으로 이어집니다.")
    }
    static var quitProcessingTitle: String { t("Post-Processing in Progress", "정본 전사가 진행 중입니다") }
    static var quitProcessingBody: String {
        t("Your audio is already saved safely. Quitting now pauses transcription and resumes automatically next launch.", "녹음 오디오는 이미 안전하게 저장되어 있습니다. 지금 종료하면 전사를 잠시 멈추고 다음 실행 시 이어서 완료합니다.")
    }
    static var quitStopAndQuitBtn: String { t("Save & Quit", "안전 봉인 후 종료") }
    static var quitPauseAndQuitBtn: String { t("Pause & Quit", "잠시 멈추고 종료") }
    static var quitCancelBtn: String { t("Cancel", "취소") }
    static func alertUnexpectedStopTitle() -> String {
        t("Recording Stopped Unexpectedly", "녹음이 예기치 않게 중단되었습니다")
    }
    static func bannerUnexpectedStop(time: String, exitCode: Int32) -> String {
        t(
            "⚠️ Recording crashed at \(time) (exit \(exitCode))",
            "⚠️ \(time)에 녹음이 비정상 종료되었습니다 (exit \(exitCode))"
        )
    }
    static func bannerPostprocessFailed() -> String {
        t(
            "⚠️ Audio saved · Post-processing failed",
            "⚠️ 오디오 저장 완료 · 정본 후처리 실패"
        )
    }
    static func bannerStartFailed(exitCode: Int32) -> String {
        t(
            "⚠️ Recording failed to start (exit \(exitCode))",
            "⚠️ 녹음을 시작하지 못했습니다 (exit \(exitCode))"
        )
    }
    static func detailUnexpectedStop(logPath: String) -> String {
        t(
            "Recording stopped mid-session. Check recordings folder or log: \(logPath)",
            "회의 도중 녹음이 중단되었습니다. 녹음 폴더와 로그를 확인하세요: \(logPath)"
        )
    }
    static func detailAudioSavedRetry(_ retry: String) -> String {
        t(
            "Audio segments are safely saved. Retry: \(retry)",
            "녹음 파일은 안전하게 저장되었습니다. 재시도: \(retry)"
        )
    }

    static var statusProcessing: String {
        t("⏳ Finalizing canonical diarization & transcript...", "⏳ 종료 후 정본 화자분리·전사 중...")
    }
    static var processingHint: String {
        t("Running full 6ch + DoA canonical diarization and transcription.", "6채널 + DoA 전체 녹음으로 고정밀 정본을 확정 중입니다.")
    }
    static var menuProcessing: String { t("Finalizing diarization...", "정본 화자분리 중...") }
    static var menuProcessingShort: String { t("⏳ Finalizing...", "⏳ 정리 중...") }
    static var overlapTag: String { t(" [overlap]", " [겹침]") }

    static var micDeniedTitle: String { t("Microphone Access Disabled", "마이크 권한이 꺼져 있습니다") }
    static var micDeniedBody: String {
        t(
            "Enable MeetingContext in System Settings > Privacy & Security > Microphone, then try again.",
            "시스템 설정 > 개인정보 보호 및 보안 > 마이크에서 MeetingContext 스위치를 켠 뒤 다시 시도해 주세요."
        )
    }
    static var notifyErrorTitle: String { t("MeetingContext Error", "MeetingContext 오류") }
    static var notifyStartFailedBody: String {
        t(
            "Could not start recording. Check USB connection or allow the default Mac mic.",
            "녹음을 시작하지 못했습니다. USB 연결 또는 '기본 맥 마이크 허용' 옵션을 확인하세요."
        )
    }
    static var notifyStartedTitle: String { t("Recording Started", "회의 녹음 시작") }
    static var notifyStartedLiveBody: String {
        t("Live speaker diarization and AI agent sharing active.", "실시간 화자분리 및 AI 에이전트 공유 중입니다.")
    }
    static var notifyStartedRawBody: String {
        t("Recording 6ch audio and DoA telemetry.", "6채널 + DoA 기록 중입니다.")
    }
    static var alertLaunchFailTitle: String { t("Failed to Start Recording", "녹음 실행 실패") }
    static var notifyDiarizingTitle: String { t("Recording Stopped · Finalizing", "녹음 종료 · 정본 정리 시작") }
    static var notifyDiarizingBody: String {
        t("Running 6ch + DoA canonical diarization and transcription.", "6채널 + DoA 고정밀 화자분리·전사를 진행 중입니다.")
    }
    static var notifyDoneTranscriptTitle: String { t("Transcript & Diarization Ready", "정본 전사·화자분리 완료") }
    static var notifyDoneSavedTitle: String { t("Meeting Stopped · Saved", "회의 종료 · 저장 완료") }
    static var unknownError: String { t("Unknown error", "알 수 없는 오류") }
    static var notifyContextCopiedTitle: String { t("Live Context Copied", "라이브 컨텍스트 복사됨") }
    static var notifyContextCopiedBody: String {
        t("Copied current meeting summary and recent turns to clipboard.", "현재 회의 요약·최근 발화를 클립보드에 복사했습니다.")
    }
    static var notifyBusPathCopiedTitle: String { t("Bus Path Copied", "버스 경로 복사됨") }
}

struct AppConfigFile: Decodable {
    let cli_bin: String?
    let recordings_dir: String?
    let bus_dir: String?
    let hub_url: String?
    let language: String?
}

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var statusItem: NSStatusItem!
    private var window: NSWindow!

    private var cliBin: String = ""
    private var recordingsDir: String = ""
    private var busDir: String = ""
    private var defaultConfigLanguage: String = "auto"
    private let launchAgentLabel = "io.github.meeting-context.app"
    private var launchAgentPath: String {
        (NSHomeDirectory() as NSString).appendingPathComponent("Library/LaunchAgents/\(launchAgentLabel).plist")
    }
    private let logPath = (NSTemporaryDirectory() as NSString).appendingPathComponent("meeting-context-app.log")

    private enum AppState {
        case idle
        case recording
        case processing
    }

    private var state: AppState = .idle
    private var connected: Bool = false
    private var channels: Int = 0
    private var fwVersion: String = ""
    private var liveSttReady: Bool = false
    private var lastElapsed: Double = 0
    private var lastDoa: Int? = nil
    private var lastRms: Double = 0
    private var lastDoaRows: Int = 0
    private var detectedSpeakers: Int = 0
    private var liveTurnsCount: Int = 0
    private var zeroWarn: Bool = false
    private var silenceWarn: Bool = false
    private var clipWarn: Bool = false
    private var diskWarn: Bool = false
    private var sttDroppedChunks: Int = 0
    private var sttUnavailable: Bool = false
    private var activeSegmentIndex: Int = 1
    private var userRequestedStop: Bool = false
    private var sleepSealedDuringRecording: Bool = false
    private var receivedDoneEvent: Bool = false
    private var receivedErrorEvent: Bool = false
    private var lastErrorBanner: String? = nil
    private var lastErrorDetail: String? = nil
    private var lastErrorStorageSaved: Bool = false
    private var pendingResumeCount: Int = 0
    private var sleepActivityToken: NSObjectProtocol? = nil
    private var latestTxtPath: String? = nil

    private var finalizedLines: [String] = []
    private var currentPartialLine: String = ""

    private var activeProcess: Process? = nil
    private var pollTimer: Timer? = nil

    private var statusLabel: NSTextField!
    private var liveMetricLabel: NSTextField!
    private var levelBar: NSProgressIndicator!
    private var primaryButton: NSButton!
    private var nameField: NSTextField!
    private var projectField: NSTextField!
    private var languagePopup: NSPopUpButton!
    private var speakerModeSeg: NSSegmentedControl!
    private var speakerCountLabel: NSTextField!
    private var speakerStepper: NSStepper!
    private var speakerHintLabel: NSTextField!
    private var liveSttCheck: NSButton!
    private var autoCheck: NSButton!
    private var allowAnyMicCheck: NSButton!
    private var transcriptScroll: NSScrollView!
    private var transcriptView: NSTextView!
    private var openLatestButton: NSButton!
    private var copyBusButton: NSButton!

    private var statusInfoItem: NSMenuItem!
    private var toggleRecordItem: NSMenuItem!
    private var openLatestItem: NSMenuItem!
    private var resumePendingItem: NSMenuItem!
    private var loginItemMenu: NSMenuItem!

    private var selectedLanguage: String {
        get {
            let saved = UserDefaults.standard.string(forKey: "selectedLanguage") ?? defaultConfigLanguage
            return L10n.languageOptions.contains(where: { $0.code == saved }) ? saved : "auto"
        }
        set {
            let valid = L10n.languageOptions.contains(where: { $0.code == newValue }) ? newValue : "auto"
            UserDefaults.standard.set(valid, forKey: "selectedLanguage")
        }
    }

    private var speakerAutoMode: Bool {
        get {
            if UserDefaults.standard.object(forKey: "speakerAutoMode") == nil { return true }
            return UserDefaults.standard.bool(forKey: "speakerAutoMode")
        }
        set { UserDefaults.standard.set(newValue, forKey: "speakerAutoMode") }
    }

    private var fixedSpeakerCount: Int {
        get {
            let v = UserDefaults.standard.integer(forKey: "fixedSpeakerCount")
            return v >= 1 && v <= 30 ? v : 3
        }
        set {
            let clamped = max(1, min(30, newValue))
            UserDefaults.standard.set(clamped, forKey: "fixedSpeakerCount")
        }
    }

    private var effectiveSpeakersArg: Int {
        speakerAutoMode ? 0 : fixedSpeakerCount
    }

    private var liveSttEnabled: Bool {
        get {
            if UserDefaults.standard.object(forKey: "liveSttEnabled") == nil { return true }
            return UserDefaults.standard.bool(forKey: "liveSttEnabled")
        }
        set { UserDefaults.standard.set(newValue, forKey: "liveSttEnabled") }
    }

    private var autoProcess: Bool {
        get {
            if UserDefaults.standard.object(forKey: "autoProcess") == nil { return true }
            return UserDefaults.standard.bool(forKey: "autoProcess")
        }
        set { UserDefaults.standard.set(newValue, forKey: "autoProcess") }
    }

    private var allowAnyMic: Bool {
        get { UserDefaults.standard.bool(forKey: "allowAnyMic") }
        set { UserDefaults.standard.set(newValue, forKey: "allowAnyMic") }
    }

    private func expandHome(_ path: String) -> String {
        if path.hasPrefix("~/") {
            return (NSHomeDirectory() as NSString).appendingPathComponent(String(path.dropFirst(2)))
        }
        return path
    }

    private func loadConfiguration() {
        let home = NSHomeDirectory()
        let env = ProcessInfo.processInfo.environment
        let cfgPath = env["MEETING_CONTEXT_CONFIG"]
            ?? "\(home)/.config/meeting-context/config.json"
        var parsed: AppConfigFile? = nil
        if let data = FileManager.default.contents(atPath: cfgPath) {
            parsed = try? JSONDecoder().decode(AppConfigFile.self, from: data)
        }

        recordingsDir = expandHome(
            env["MEETING_CONTEXT_RECORDINGS_DIR"]
                ?? parsed?.recordings_dir
                ?? "\(home)/Documents/MeetingContext"
        )
        busDir = expandHome(
            env["MEETING_CONTEXT_BUS_DIR"]
                ?? parsed?.bus_dir
                ?? "\(home)/.local/share/meeting-context/live-meeting"
        )

        if let cfgLang = (env["MEETING_CONTEXT_LANGUAGE"] ?? parsed?.language)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
           L10n.languageOptions.contains(where: { $0.code == cfgLang }) {
            defaultConfigLanguage = cfgLang
        }

        var cliCandidates: [String] = [
            env["MEETING_CONTEXT_BIN"],
            parsed?.cli_bin.map { expandHome($0) },
            "\(home)/.local/bin/meeting-context",
            "/opt/homebrew/bin/meeting-context",
            "/usr/local/bin/meeting-context",
        ].compactMap { $0 }

        if let pathEnv = env["PATH"] {
            for entry in pathEnv.split(separator: ":") {
                cliCandidates.append("\(entry)/meeting-context")
            }
        }

        cliBin = cliCandidates.first(where: { FileManager.default.isExecutableFile(atPath: $0) })
            ?? "\(home)/.local/bin/meeting-context"
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        loadConfiguration()
        NSApp.applicationIconImage = makeDockIcon(recording: false)
        setupMainMenu()
        buildStatusItem()
        buildWindow()
        refreshLatestTranscript()
        requestMicPermissionIfNeeded()
        updateUI()
        checkHardwareAsync()
        registerSleepWakeNotifications()
        scanAndMaybeResumePending(autoStart: autoProcess)
        showWindow()

        pollTimer = Timer.scheduledTimer(withTimeInterval: 10.0, repeats: true) { [weak self] _ in
            guard let self = self, self.state == .idle else { return }
            self.checkHardwareAsync()
        }
    }

    private func beginSleepPrevention(reason: String) {
        if sleepActivityToken != nil { return }
        sleepActivityToken = ProcessInfo.processInfo.beginActivity(
            options: [.idleSystemSleepDisabled, .suddenTerminationDisabled, .userInitiated],
            reason: reason
        )
    }

    private func endSleepPrevention() {
        if let tok = sleepActivityToken {
            ProcessInfo.processInfo.endActivity(tok)
            sleepActivityToken = nil
        }
    }

    private func registerSleepWakeNotifications() {
        let nc = NSWorkspace.shared.notificationCenter
        nc.addObserver(self, selector: #selector(onSystemWillSleep(_:)), name: NSWorkspace.willSleepNotification, object: nil)
        nc.addObserver(self, selector: #selector(onSystemDidWake(_:)), name: NSWorkspace.didWakeNotification, object: nil)
    }

    @objc private func onSystemWillSleep(_ note: Notification) {
        appendLog("System willSleepNotification received (state=\(state))")
        if state == .recording, let proc = activeProcess, proc.isRunning {
            sleepSealedDuringRecording = true
            userRequestedStop = true
            kill(proc.processIdentifier, SIGUSR1)
            let deadline = Date().addingTimeInterval(1.2)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
        }
    }

    @objc private func onSystemDidWake(_ note: Notification) {
        appendLog("System didWakeNotification received (state=\(state), sleepSealed=\(sleepSealedDuringRecording))")
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
            guard let self = self else { return }
            self.checkHardwareAsync()
            if self.sleepSealedDuringRecording {
                self.sleepSealedDuringRecording = false
                self.lastErrorStorageSaved = true
                self.lastErrorBanner = L10n.notifySleepSealedBanner
                self.lastErrorDetail = L10n.notifySleepSealedDetail
                self.updateUI()
                self.notify(title: L10n.notifySleepSealedBanner, body: L10n.notifySleepSealedDetail)
            }
            self.scanAndMaybeResumePending(autoStart: self.autoProcess)
        }
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if state == .recording {
            NSApp.activate(ignoringOtherApps: true)
            let alert = NSAlert()
            alert.messageText = L10n.quitRecordingTitle
            alert.informativeText = L10n.quitRecordingBody
            alert.alertStyle = .warning
            alert.addButton(withTitle: L10n.quitStopAndQuitBtn)
            alert.addButton(withTitle: L10n.quitCancelBtn)
            if alert.runModal() != .alertFirstButtonReturn {
                return .terminateCancel
            }
            if let proc = activeProcess, proc.isRunning {
                userRequestedStop = true
                kill(proc.processIdentifier, SIGUSR1)
                let deadline = Date().addingTimeInterval(3.5)
                while proc.isRunning && Date() < deadline {
                    Thread.sleep(forTimeInterval: 0.1)
                }
            }
        } else if state == .processing {
            NSApp.activate(ignoringOtherApps: true)
            let alert = NSAlert()
            alert.messageText = L10n.quitProcessingTitle
            alert.informativeText = L10n.quitProcessingBody
            alert.alertStyle = .informational
            alert.addButton(withTitle: L10n.quitPauseAndQuitBtn)
            alert.addButton(withTitle: L10n.quitCancelBtn)
            if alert.runModal() != .alertFirstButtonReturn {
                return .terminateCancel
            }
        }
        return .terminateNow
    }

    func applicationWillTerminate(_ notification: Notification) {
        endSleepPrevention()
        if let proc = activeProcess, proc.isRunning {
            kill(proc.processIdentifier, state == .recording ? SIGUSR1 : SIGINT)
            let deadline = Date().addingTimeInterval(3.5)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.1)
            }
            if proc.isRunning { proc.terminate() }
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showWindow()
        return true
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        window.orderOut(nil)
        return false
    }

    private func makeDockIcon(recording: Bool) -> NSImage {
        let size = NSSize(width: 256, height: 256)
        let img = NSImage(size: size)
        img.lockFocus()
        let rect = NSRect(origin: .zero, size: size).insetBy(dx: 16, dy: 16)
        let path = NSBezierPath(roundedRect: rect, xRadius: 52, yRadius: 52)
        let c1 = recording ? NSColor(red: 0.90, green: 0.16, blue: 0.22, alpha: 1.0) : NSColor(red: 0.08, green: 0.44, blue: 0.92, alpha: 1.0)
        let c2 = recording ? NSColor(red: 0.65, green: 0.07, blue: 0.14, alpha: 1.0) : NSColor(red: 0.04, green: 0.22, blue: 0.58, alpha: 1.0)
        NSGradient(starting: c1, ending: c2)?.draw(in: path, angle: -90)
        if let sym = NSImage(systemSymbolName: recording ? "waveform.circle.fill" : "mic.fill", accessibilityDescription: nil) {
            let cfg = NSImage.SymbolConfiguration(pointSize: 120, weight: .semibold)
            let styled = sym.withSymbolConfiguration(cfg) ?? sym
            let symSize = styled.size
            let drawRect = NSRect(
                x: (size.width - symSize.width) / 2,
                y: (size.height - symSize.height) / 2,
                width: symSize.width,
                height: symSize.height
            )
            NSColor.white.set()
            styled.draw(in: drawRect, from: .zero, operation: .sourceOver, fraction: 1.0)
        }
        img.unlockFocus()
        return img
    }

    private func setupMainMenu() {
        let mainMenu = NSMenu()
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: L10n.menuShowWindow, action: #selector(onShowWindow), keyEquivalent: "1")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: L10n.menuQuitApp, action: #selector(onQuit), keyEquivalent: "q")
        appMenuItem.submenu = appMenu
        NSApp.mainMenu = mainMenu
    }

    private func buildStatusItem() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        let menu = NSMenu()
        menu.autoenablesItems = false

        statusInfoItem = NSMenuItem(title: L10n.statusChecking, action: nil, keyEquivalent: "")
        statusInfoItem.isEnabled = false
        menu.addItem(statusInfoItem)

        let showItem = NSMenuItem(title: L10n.statusOpenWindow, action: #selector(onShowWindow), keyEquivalent: "")
        showItem.target = self
        menu.addItem(showItem)
        menu.addItem(NSMenuItem.separator())

        toggleRecordItem = NSMenuItem(title: L10n.statusStartMeeting, action: #selector(onToggleRecord), keyEquivalent: "")
        toggleRecordItem.target = self
        menu.addItem(toggleRecordItem)

        let copyBusItem = NSMenuItem(title: L10n.statusCopyContext, action: #selector(onCopyBusPath), keyEquivalent: "")
        copyBusItem.target = self
        menu.addItem(copyBusItem)

        openLatestItem = NSMenuItem(title: L10n.statusOpenLatest, action: #selector(onOpenLatest), keyEquivalent: "")
        openLatestItem.target = self
        menu.addItem(openLatestItem)

        resumePendingItem = NSMenuItem(title: L10n.statusNoPending, action: #selector(onResumePending), keyEquivalent: "")
        resumePendingItem.target = self
        resumePendingItem.isEnabled = false
        menu.addItem(resumePendingItem)

        let openFolderItem = NSMenuItem(title: L10n.statusOpenFolder, action: #selector(onOpenFolder), keyEquivalent: "")
        openFolderItem.target = self
        menu.addItem(openFolderItem)

        menu.addItem(NSMenuItem.separator())

        loginItemMenu = NSMenuItem(title: L10n.statusLaunchAtLogin, action: #selector(onToggleLoginItem), keyEquivalent: "")
        loginItemMenu.target = self
        loginItemMenu.state = FileManager.default.fileExists(atPath: launchAgentPath) ? .on : .off
        menu.addItem(loginItemMenu)

        let quitItem = NSMenuItem(title: L10n.statusQuit, action: #selector(onQuit), keyEquivalent: "")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu
    }

    private func buildWindow() {
        let w: CGFloat = 480
        let h: CGFloat = 508
        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: w, height: h),
            styleMask: [.titled, .closable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        window.title = L10n.windowTitle
        window.isReleasedWhenClosed = false
        window.level = .floating
        window.delegate = self
        window.center()

        let root = NSView(frame: NSRect(x: 0, y: 0, width: w, height: h))
        window.contentView = root

        buildStatusSection(in: root)
        buildMetadataSection(in: root)
        buildSpeakerSection(in: root)
        buildOptionsSection(in: root)
        buildTranscriptSection(in: root)
        buildActionBar(in: root)
    }

    private func buildStatusSection(in root: NSView) {
        statusLabel = NSTextField(labelWithString: L10n.statusChecking)
        statusLabel.frame = NSRect(x: 20, y: 468, width: 440, height: 22)
        statusLabel.font = NSFont.systemFont(ofSize: 13.5, weight: .semibold)
        root.addSubview(statusLabel)

        liveMetricLabel = NSTextField(labelWithString: L10n.idleCheckinPrompt)
        liveMetricLabel.frame = NSRect(x: 20, y: 446, width: 440, height: 18)
        liveMetricLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .regular)
        liveMetricLabel.textColor = .secondaryLabelColor
        root.addSubview(liveMetricLabel)

        levelBar = NSProgressIndicator(frame: NSRect(x: 20, y: 430, width: 440, height: 8))
        levelBar.isIndeterminate = false
        levelBar.minValue = 0.0
        levelBar.maxValue = 1.0
        levelBar.doubleValue = 0.0
        root.addSubview(levelBar)

        primaryButton = NSButton(title: L10n.startRecordingButton, target: self, action: #selector(onToggleRecord))
        primaryButton.frame = NSRect(x: 20, y: 378, width: 440, height: 42)
        primaryButton.bezelStyle = .rounded
        primaryButton.font = NSFont.systemFont(ofSize: 15, weight: .bold)
        primaryButton.keyEquivalent = "\r"
        root.addSubview(primaryButton)
    }

    private func buildMetadataSection(in root: NSView) {
        let nameTitle = NSTextField(labelWithString: L10n.labelMeeting)
        nameTitle.frame = NSRect(x: 20, y: 342, width: 60, height: 20)
        nameTitle.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        root.addSubview(nameTitle)

        nameField = NSTextField(frame: NSRect(x: 84, y: 339, width: 152, height: 24))
        nameField.placeholderString = L10n.placeholderMeeting
        nameField.font = NSFont.systemFont(ofSize: 12.5)
        root.addSubview(nameField)

        let projTitle = NSTextField(labelWithString: L10n.labelProject)
        projTitle.frame = NSRect(x: 246, y: 342, width: 52, height: 20)
        projTitle.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        root.addSubview(projTitle)

        projectField = NSTextField(frame: NSRect(x: 302, y: 339, width: 158, height: 24))
        projectField.placeholderString = L10n.placeholderProject
        projectField.font = NSFont.systemFont(ofSize: 12)
        root.addSubview(projectField)

        let langTitle = NSTextField(labelWithString: L10n.labelLanguage)
        langTitle.frame = NSRect(x: 20, y: 308, width: 60, height: 20)
        langTitle.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        root.addSubview(langTitle)

        languagePopup = NSPopUpButton(frame: NSRect(x: 84, y: 304, width: 184, height: 26), pullsDown: false)
        for option in L10n.languageOptions {
            languagePopup.addItem(withTitle: option.label)
            languagePopup.lastItem?.representedObject = option.code
        }
        if let idx = L10n.languageOptions.firstIndex(where: { $0.code == selectedLanguage }) {
            languagePopup.selectItem(at: idx)
        }
        languagePopup.target = self
        languagePopup.action = #selector(onLanguageChanged)
        root.addSubview(languagePopup)

        let langHintLabel = NSTextField(labelWithString: L10n.languageHint)
        langHintLabel.frame = NSRect(x: 276, y: 309, width: 184, height: 16)
        langHintLabel.font = NSFont.systemFont(ofSize: 11)
        langHintLabel.textColor = .secondaryLabelColor
        root.addSubview(langHintLabel)
    }

    private func buildSpeakerSection(in root: NSView) {
        let spkTitle = NSTextField(labelWithString: L10n.labelSpeakers)
        spkTitle.frame = NSRect(x: 20, y: 270, width: 60, height: 20)
        spkTitle.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        root.addSubview(spkTitle)

        speakerModeSeg = NSSegmentedControl(
            labels: [L10n.speakerSegAuto, L10n.speakerSegFixed],
            trackingMode: .selectOne,
            target: self,
            action: #selector(onSpeakerModeChanged)
        )
        speakerModeSeg.frame = NSRect(x: 84, y: 266, width: 236, height: 26)
        speakerModeSeg.selectedSegment = speakerAutoMode ? 0 : 1
        root.addSubview(speakerModeSeg)

        speakerCountLabel = NSTextField(labelWithString: L10n.speakerCount(fixedSpeakerCount))
        speakerCountLabel.frame = NSRect(x: 326, y: 269, width: 80, height: 20)
        speakerCountLabel.alignment = .right
        speakerCountLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 13, weight: .semibold)
        root.addSubview(speakerCountLabel)

        speakerStepper = NSStepper(frame: NSRect(x: 412, y: 266, width: 20, height: 26))
        speakerStepper.minValue = 1
        speakerStepper.maxValue = 30
        speakerStepper.increment = 1
        speakerStepper.integerValue = fixedSpeakerCount
        speakerStepper.valueWraps = false
        speakerStepper.target = self
        speakerStepper.action = #selector(onSpeakerStepperChanged)
        root.addSubview(speakerStepper)

        speakerHintLabel = NSTextField(labelWithString: "")
        speakerHintLabel.frame = NSRect(x: 84, y: 246, width: 376, height: 16)
        speakerHintLabel.font = NSFont.systemFont(ofSize: 11)
        speakerHintLabel.textColor = .secondaryLabelColor
        root.addSubview(speakerHintLabel)
    }

    private func buildOptionsSection(in root: NSView) {
        liveSttCheck = NSButton(checkboxWithTitle: L10n.checkLiveStt, target: self, action: #selector(onLiveSttChanged))
        liveSttCheck.frame = NSRect(x: 20, y: 218, width: 440, height: 20)
        liveSttCheck.state = liveSttEnabled ? .on : .off
        liveSttCheck.font = NSFont.systemFont(ofSize: 12)
        root.addSubview(liveSttCheck)

        autoCheck = NSButton(checkboxWithTitle: L10n.checkAutoProcess, target: self, action: #selector(onAutoCheckChanged))
        autoCheck.frame = NSRect(x: 20, y: 194, width: 440, height: 20)
        autoCheck.state = autoProcess ? .on : .off
        autoCheck.font = NSFont.systemFont(ofSize: 12)
        root.addSubview(autoCheck)

        allowAnyMicCheck = NSButton(checkboxWithTitle: L10n.checkAllowAnyMic, target: self, action: #selector(onAllowAnyMicChanged))
        allowAnyMicCheck.frame = NSRect(x: 20, y: 170, width: 440, height: 20)
        allowAnyMicCheck.state = allowAnyMic ? .on : .off
        allowAnyMicCheck.font = NSFont.systemFont(ofSize: 11.5)
        root.addSubview(allowAnyMicCheck)
    }

    private func buildTranscriptSection(in root: NSView) {
        let liveTitle = NSTextField(labelWithString: L10n.liveTranscriptHeader)
        liveTitle.frame = NSRect(x: 20, y: 146, width: 440, height: 16)
        liveTitle.font = NSFont.systemFont(ofSize: 11.5, weight: .semibold)
        liveTitle.textColor = .secondaryLabelColor
        root.addSubview(liveTitle)

        transcriptScroll = NSScrollView(frame: NSRect(x: 20, y: 54, width: 440, height: 88))
        transcriptScroll.hasVerticalScroller = true
        transcriptScroll.borderType = .bezelBorder
        transcriptView = NSTextView(frame: NSRect(x: 0, y: 0, width: 424, height: 88))
        transcriptView.isEditable = false
        transcriptView.isSelectable = true
        transcriptView.font = NSFont.monospacedSystemFont(ofSize: 11.5, weight: .regular)
        transcriptView.textContainerInset = NSSize(width: 6, height: 6)
        transcriptView.string = L10n.liveTranscriptPlaceholder
        transcriptScroll.documentView = transcriptView
        root.addSubview(transcriptScroll)
    }

    private func buildActionBar(in root: NSView) {
        copyBusButton = NSButton(title: L10n.btnCopyContext, target: self, action: #selector(onCopyBusPath))
        copyBusButton.frame = NSRect(x: 20, y: 14, width: 126, height: 30)
        copyBusButton.bezelStyle = .rounded
        root.addSubview(copyBusButton)

        openLatestButton = NSButton(title: L10n.btnLatest, target: self, action: #selector(onOpenLatest))
        openLatestButton.frame = NSRect(x: 154, y: 14, width: 112, height: 30)
        openLatestButton.bezelStyle = .rounded
        root.addSubview(openLatestButton)

        let openFolderBtn = NSButton(title: L10n.btnFolder, target: self, action: #selector(onOpenFolder))
        openFolderBtn.frame = NSRect(x: 274, y: 14, width: 98, height: 30)
        openFolderBtn.bezelStyle = .rounded
        root.addSubview(openFolderBtn)

        let recheckBtn = NSButton(title: L10n.btnCheck, target: self, action: #selector(onRecheck))
        recheckBtn.frame = NSRect(x: 380, y: 14, width: 80, height: 30)
        recheckBtn.bezelStyle = .rounded
        root.addSubview(recheckBtn)
    }

    private func showWindow() {
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
    }

    private func requestMicPermissionIfNeeded() {
        let status = AVCaptureDevice.authorizationStatus(for: .audio)
        if status == .notDetermined {
            AVCaptureDevice.requestAccess(for: .audio) { granted in
                DispatchQueue.main.async { self.appendLog("Mic permission granted=\(granted)") }
            }
        }
    }

    private func formatMMSS(_ seconds: Double) -> String {
        let total = max(0, Int(seconds))
        let h = total / 3600
        let m = (total % 3600) / 60
        let s = total % 60
        if h > 0 {
            return String(format: "%02d:%02d:%02d", h, m, s)
        }
        return String(format: "%02d:%02d", m, s)
    }

    private func refreshTranscriptView() {
        var lines = finalizedLines.suffix(40).map { $0 }
        if !currentPartialLine.isEmpty {
            lines.append(currentPartialLine)
        }
        transcriptView.string = lines.isEmpty
            ? L10n.liveTranscriptPlaceholder
            : lines.joined(separator: "\n")
        transcriptView.scrollToEndOfDocument(nil)
    }

    private func updateSpeakerControls() {
        let idle = (state == .idle)
        speakerModeSeg.selectedSegment = speakerAutoMode ? 0 : 1
        speakerModeSeg.isEnabled = idle
        speakerCountLabel.stringValue = speakerAutoMode ? L10n.speakerUnlimited : L10n.speakerCount(fixedSpeakerCount)
        speakerCountLabel.textColor = speakerAutoMode ? .secondaryLabelColor : .labelColor
        speakerStepper.integerValue = fixedSpeakerCount
        speakerStepper.isEnabled = idle && !speakerAutoMode
        speakerStepper.isHidden = speakerAutoMode
        speakerHintLabel.stringValue = speakerAutoMode
            ? L10n.speakerHintAuto
            : L10n.speakerHintFixed(fixedSpeakerCount)
    }

    private func updateUI() {
        updateSpeakerControls()

        if let button = statusItem.button {
            switch state {
            case .idle:
                if lastErrorBanner != nil {
                    button.image = nil
                    button.title = "⚠️"
                } else {
                    let symName = connected ? "mic.fill" : "mic.slash"
                    if let sym = NSImage(systemSymbolName: symName, accessibilityDescription: "MeetingContext") {
                        sym.isTemplate = true
                        button.image = sym
                        button.title = ""
                    } else {
                        button.title = connected ? "🎙️" : "🔇"
                    }
                }
            case .recording:
                button.image = nil
                let tStr = formatMMSS(lastElapsed)
                button.title = (zeroWarn || diskWarn || silenceWarn) ? "⚠️\(tStr)" : "🔴\(tStr)"
            case .processing:
                button.image = nil
                button.title = "⏳"
            }
        }

        switch state {
        case .idle:
            NSApp.applicationIconImage = makeDockIcon(recording: false)
            levelBar.doubleValue = 0.0
            let sttTag = liveSttReady ? L10n.sttReady : L10n.sttMissing
            if let errBanner = lastErrorBanner {
                statusLabel.stringValue = errBanner
                statusLabel.textColor = lastErrorStorageSaved ? .systemOrange : .systemRed
                statusInfoItem.title = errBanner
                liveMetricLabel.stringValue = lastErrorDetail ?? L10n.detailUnexpectedStop(logPath: logPath)
            } else if connected {
                statusLabel.stringValue = L10n.statusConnected(fw: fwVersion, ch: channels, stt: sttTag)
                statusLabel.textColor = NSColor.systemGreen
                statusInfoItem.title = statusLabel.stringValue
                liveMetricLabel.stringValue = L10n.idleConnectedHint
            } else {
                statusLabel.stringValue = allowAnyMic
                    ? L10n.statusFallbackMic(stt: sttTag)
                    : L10n.statusDisconnected(stt: sttTag)
                statusLabel.textColor = allowAnyMic ? .systemOrange : .secondaryLabelColor
                statusInfoItem.title = statusLabel.stringValue
                liveMetricLabel.stringValue = L10n.disconnectedHint
            }
            primaryButton.title = L10n.startRecordingButton
            primaryButton.isEnabled = true
            nameField.isEnabled = true
            projectField.isEnabled = true
            languagePopup.isEnabled = true
            liveSttCheck.isEnabled = true
            autoCheck.isEnabled = true
            allowAnyMicCheck.isEnabled = true
            toggleRecordItem.title = L10n.statusStartMeeting
            toggleRecordItem.isEnabled = true

        case .recording:
            NSApp.applicationIconImage = makeDockIcon(recording: true)
            let tStr = formatMMSS(lastElapsed)
            let doaStr = lastDoa != nil ? "\(lastDoa!)°" : "--°"
            levelBar.doubleValue = min(1.0, sqrt(max(0.0, lastRms)) * 2.2)
            if zeroWarn {
                statusLabel.stringValue = L10n.statusSilentWarn(tStr)
                statusLabel.textColor = .systemOrange
                liveMetricLabel.stringValue = L10n.silentHint
            } else {
                let clipTag = clipWarn ? L10n.clipTag : ""
                let diskTag = diskWarn ? L10n.lowDiskTag : ""
                let silTag = silenceWarn ? L10n.silenceTag : ""
                statusLabel.stringValue = L10n.statusLive(time: tStr, doa: doaStr, speakers: detectedSpeakers, clip: clipTag, disk: diskTag, silence: silTag)
                statusLabel.textColor = (diskWarn || silenceWarn) ? .systemOrange : .systemRed
                if sttUnavailable {
                    liveMetricLabel.stringValue = L10n.captionsUnavailable
                    statusLabel.textColor = .systemOrange
                } else {
                    liveMetricLabel.stringValue = L10n.liveMetrics(rms: lastRms, doaRows: lastDoaRows, turns: liveTurnsCount, segmentIndex: activeSegmentIndex, sttDropped: sttDroppedChunks)
                }
            }
            primaryButton.title = autoProcess ? L10n.stopFinalizeButton : L10n.stopMeetingButton
            primaryButton.isEnabled = true
            nameField.isEnabled = false
            projectField.isEnabled = false
            languagePopup.isEnabled = false
            liveSttCheck.isEnabled = false
            autoCheck.isEnabled = false
            allowAnyMicCheck.isEnabled = false
            statusInfoItem.title = statusLabel.stringValue
            toggleRecordItem.title = primaryButton.title
            toggleRecordItem.isEnabled = true

        case .processing:
            statusLabel.stringValue = L10n.statusProcessing
            statusLabel.textColor = .systemBlue
            liveMetricLabel.stringValue = L10n.processingHint
            primaryButton.title = L10n.processingButton
            primaryButton.isEnabled = false
            nameField.isEnabled = false
            projectField.isEnabled = false
            languagePopup.isEnabled = false
            liveSttCheck.isEnabled = false
            autoCheck.isEnabled = false
            allowAnyMicCheck.isEnabled = false
            statusInfoItem.title = L10n.menuProcessing
            toggleRecordItem.title = L10n.menuProcessingShort
            toggleRecordItem.isEnabled = false
        }

        let hasLatest = (latestTxtPath != nil)
        openLatestButton.isEnabled = hasLatest
        openLatestItem.isEnabled = hasLatest
        if let p = latestTxtPath {
            openLatestItem.title = L10n.statusOpenLatestNamed((p as NSString).lastPathComponent)
        } else {
            openLatestItem.title = L10n.statusNoLatest
        }

        if pendingResumeCount > 0 {
            resumePendingItem.title = L10n.statusResumePending(pendingResumeCount)
            resumePendingItem.isEnabled = (state == .idle)
        } else {
            resumePendingItem.title = L10n.statusNoPending
            resumePendingItem.isEnabled = false
        }
    }

    private func mergedProcessEnvironment(unbuffered: Bool = false) -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let defaults = ["\(NSHomeDirectory())/.local/bin", "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]
        let existing = (env["PATH"] ?? "").split(separator: ":").map(String.init)
        var combined: [String] = []
        for entry in existing + defaults where !entry.isEmpty && !combined.contains(entry) {
            combined.append(entry)
        }
        env["PATH"] = combined.joined(separator: ":")
        if unbuffered {
            env["PYTHONUNBUFFERED"] = "1"
        }
        return env
    }

    private func checkHardwareAsync() {
        DispatchQueue.global(qos: .utility).async {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: self.cliBin)
            proc.arguments = ["check", "--json"]
            proc.environment = self.mergedProcessEnvironment()
            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = FileHandle.nullDevice
            do {
                try proc.run()
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                proc.waitUntilExit()
                if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                    let isConn = (obj["connected"] as? Bool) ?? false
                    let audio = obj["audio"] as? [String: Any]
                    let usb = obj["usb"] as? [String: Any]
                    let ch = (audio?["channels"] as? Int) ?? 0
                    let verArr = (usb?["version"] as? [Int]) ?? []
                    let verStr = verArr.map(String.init).joined(separator: ".")
                    let sttReady = (obj["live_stt_ready"] as? Bool) ?? false
                    if let bd = obj["bus_dir"] as? String, !bd.isEmpty {
                        DispatchQueue.main.async { self.busDir = bd }
                    }
                    DispatchQueue.main.async {
                        self.connected = isConn
                        self.channels = ch
                        self.fwVersion = verStr
                        self.liveSttReady = sttReady
                        if self.state == .idle { self.updateUI() }
                    }
                }
            } catch {
                self.appendLog("check error: \(error)")
            }
        }
    }

    private func startRecording() {
        guard state == .idle else { return }
        let micStatus = AVCaptureDevice.authorizationStatus(for: .audio)
        if micStatus == .denied || micStatus == .restricted {
            showAlert(title: L10n.micDeniedTitle, body: L10n.micDeniedBody)
            return
        }
        if micStatus == .notDetermined {
            AVCaptureDevice.requestAccess(for: .audio) { granted in
                DispatchQueue.main.async { if granted { self.startRecording() } }
            }
            return
        }

        let rawName = nameField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleaned = rawName.replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: " ", with: "-")
        let name = cleaned.isEmpty ? "meeting" : cleaned
        let proj = projectField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)

        try? FileManager.default.createDirectory(atPath: recordingsDir, withIntermediateDirectories: true)

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: cliBin)
        var args = ["record", "--name", name, "--out-dir", recordingsDir, "--language", selectedLanguage, "--status-json"]
        if effectiveSpeakersArg > 0 {
            args.append(contentsOf: ["--speakers", "\(effectiveSpeakersArg)"])
        }
        if !proj.isEmpty {
            args.append(contentsOf: ["--project", proj])
        }
        if !liveSttEnabled {
            args.append("--no-live-stt")
        }
        if allowAnyMic {
            args.append("--allow-any-mic")
        }
        if autoProcess {
            args.append(contentsOf: ["--auto-diarize", "--transcribe"])
        }
        proc.arguments = args
        proc.environment = mergedProcessEnvironment(unbuffered: true)

        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        lastElapsed = 0
        lastDoa = nil
        lastRms = 0
        lastDoaRows = 0
        detectedSpeakers = 0
        liveTurnsCount = 0
        zeroWarn = false
        silenceWarn = false
        clipWarn = false
        diskWarn = false
        sttDroppedChunks = 0
        sttUnavailable = false
        activeSegmentIndex = 1
        userRequestedStop = false
        sleepSealedDuringRecording = false
        receivedDoneEvent = false
        receivedErrorEvent = false
        lastErrorBanner = nil
        lastErrorDetail = nil
        lastErrorStorageSaved = false
        finalizedLines = []
        currentPartialLine = ""
        refreshTranscriptView()
        state = .recording
        beginSleepPrevention(reason: "MeetingContext active audio recording")
        activeProcess = proc
        updateUI()

        var lineBuf = Data()
        outPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            if chunk.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            lineBuf.append(chunk)
            while let nlRange = lineBuf.range(of: Data([0x0A])) {
                let lineData = lineBuf.subdata(in: 0..<nlRange.lowerBound)
                lineBuf.removeSubrange(0..<nlRange.upperBound)
                if let obj = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any] {
                    DispatchQueue.main.async { self?.handleEvent(obj) }
                }
            }
        }

        errPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            if chunk.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            if let s = String(data: chunk, encoding: .utf8), !s.isEmpty {
                self?.appendLog(s)
            }
        }

        proc.terminationHandler = { [weak self] p in
            DispatchQueue.main.async {
                guard let self = self else { return }
                let wasState = self.state
                let elapsedAtExit = self.lastElapsed
                let stopWasRequested = self.userRequestedStop
                let gotDone = self.receivedDoneEvent
                let gotErr = self.receivedErrorEvent
                self.activeProcess = nil
                self.state = .idle
                self.endSleepPrevention()
                self.currentPartialLine = ""
                self.refreshLatestTranscript()
                self.refreshTranscriptView()

                let unexpectedExit = (p.terminationStatus != 0) || (wasState == .recording && !stopWasRequested && !gotDone)
                if unexpectedExit {
                    if !gotErr {
                        if wasState == .processing {
                            self.lastErrorStorageSaved = true
                            self.lastErrorBanner = L10n.bannerPostprocessFailed()
                            self.lastErrorDetail = L10n.detailUnexpectedStop(logPath: self.logPath)
                        } else if elapsedAtExit >= 1.0 {
                            self.lastErrorStorageSaved = false
                            self.lastErrorBanner = L10n.bannerUnexpectedStop(time: self.formatMMSS(elapsedAtExit), exitCode: p.terminationStatus)
                            self.lastErrorDetail = L10n.detailUnexpectedStop(logPath: self.logPath)
                        } else {
                            self.lastErrorStorageSaved = false
                            self.lastErrorBanner = L10n.bannerStartFailed(exitCode: p.terminationStatus)
                            self.lastErrorDetail = L10n.notifyStartFailedBody
                        }
                    }
                    self.updateUI()
                    self.checkHardwareAsync()
                    let title = elapsedAtExit >= 1.0 ? L10n.alertUnexpectedStopTitle() : L10n.notifyErrorTitle
                    let body = self.lastErrorDetail ?? L10n.notifyStartFailedBody
                    if !gotErr {
                        self.notify(title: title, body: body)
                    }
                    if elapsedAtExit >= 1.0 || wasState == .processing {
                        self.showWindow()
                        self.showAlert(title: title, body: "\(self.lastErrorBanner ?? title)\n\n\(body)")
                    }
                } else {
                    self.updateUI()
                    self.checkHardwareAsync()
                }
            }
        }

        do {
            try proc.run()
            notify(
                title: L10n.notifyStartedTitle,
                body: liveSttEnabled ? L10n.notifyStartedLiveBody : L10n.notifyStartedRawBody
            )
        } catch {
            activeProcess = nil
            state = .idle
            endSleepPrevention()
            updateUI()
            showAlert(title: L10n.alertLaunchFailTitle, body: error.localizedDescription)
        }
    }

    private func handleEvent(_ obj: [String: Any]) {
        guard let ev = obj["event"] as? String else { return }
        switch ev {
        case "started":
            if let ch = obj["channels"] as? Int { self.channels = ch }
            if let bd = obj["bus_dir"] as? String, !bd.isEmpty { self.busDir = bd }
            if let stt = obj["live_stt_status"] as? String { self.sttUnavailable = stt == "failed" || stt == "unavailable" }
            self.updateUI()
        case "tick":
            self.lastElapsed = (obj["elapsed"] as? Double) ?? self.lastElapsed
            self.lastRms = (obj["rms"] as? Double) ?? self.lastRms
            self.lastDoa = obj["doa_deg"] as? Int
            self.lastDoaRows = (obj["doa_rows"] as? Int) ?? self.lastDoaRows
            self.liveTurnsCount = (obj["live_turns"] as? Int) ?? self.liveTurnsCount
            self.detectedSpeakers = (obj["detected_speakers"] as? Int) ?? self.detectedSpeakers
            self.zeroWarn = (obj["zero_warning"] as? Bool) ?? false
            self.silenceWarn = (obj["silence_warning"] as? Bool) ?? false
            self.clipWarn = (obj["clip_warning"] as? Bool) ?? false
            self.diskWarn = (obj["disk_warning"] as? Bool) ?? self.diskWarn
            if let stt = obj["live_stt_status"] as? String { self.sttUnavailable = stt == "failed" || stt == "unavailable" }
            if let dropped = obj["stt_dropped_chunks"] as? Int {
                self.sttDroppedChunks = dropped
            }
            if let segIdx = obj["segment_index"] as? Int, segIdx > 0 {
                self.activeSegmentIndex = segIdx
            }
            self.updateUI()
        case "segment_rotated":
            if let segIdx = obj["segment_index"] as? Int, segIdx > 0 {
                self.activeSegmentIndex = segIdx
                self.appendLog("Rotated WAV segment -> part \(segIdx)")
            }
            self.updateUI()
        case "warning":
            let code = (obj["code"] as? String) ?? ""
            let msg = (obj["message"] as? String) ?? ""
            if code.hasPrefix("low_disk") {
                self.diskWarn = true
                self.notify(title: L10n.notifyLowDiskTitle, body: msg)
            } else if code == "sustained_silence" {
                self.silenceWarn = true
                self.notify(title: L10n.notifySilenceTitle, body: msg)
            } else if code == "stt_unavailable" {
                self.sttUnavailable = true
                self.currentPartialLine = ""
                self.refreshTranscriptView()
            } else if code == "stt_backpressure", let dropped = obj["stt_dropped_chunks"] as? Int {
                self.sttDroppedChunks = max(self.sttDroppedChunks, dropped)
            }
            self.appendLog("WARN[\(code)]: \(msg)")
            self.updateUI()
        case "info":
            let code = (obj["code"] as? String) ?? ""
            if code == "audio_resumed" {
                self.silenceWarn = false
                self.updateUI()
            }
        case "live_partial":
            let spk = (obj["speaker"] as? String) ?? "SPEAKER"
            let txt = (obj["text"] as? String) ?? ""
            let ang = obj["angle_deg"] as? Double
            let angStr = ang != nil ? "·\(Int(ang!))°" : ""
            self.currentPartialLine = "… [\(spk)\(angStr)] \(txt)"
            self.refreshTranscriptView()
        case "live_turn":
            let t0 = (obj["t0"] as? Double) ?? 0
            let spk = (obj["speaker"] as? String) ?? "SPEAKER"
            let txt = (obj["text"] as? String) ?? ""
            let ang = obj["angle_deg"] as? Double
            let angStr = ang != nil ? "·\(Int(ang!))°" : ""
            let ovl = (obj["overlap"] as? Bool) == true ? L10n.overlapTag : ""
            self.currentPartialLine = ""
            self.finalizedLines.append("[\(formatMMSS(t0))] \(spk)\(angStr)\(ovl): \(txt)")
            if self.finalizedLines.count > 200 {
                self.finalizedLines.removeFirst(self.finalizedLines.count - 200)
            }
            self.liveTurnsCount += 1
            self.refreshTranscriptView()
            self.updateUI()
        case "diarizing":
            self.state = .processing
            self.currentPartialLine = ""
            self.refreshTranscriptView()
            self.updateUI()
            self.notify(title: L10n.notifyDiarizingTitle, body: L10n.notifyDiarizingBody)
        case "done":
            self.receivedDoneEvent = true
            let deferred = (obj["deferred_postprocess"] as? Bool) ?? false
            if deferred {
                self.pendingResumeCount += 1
            }
            if let txt = obj["diarized_txt"] as? String, !txt.isEmpty {
                self.latestTxtPath = txt
                self.notify(title: L10n.notifyDoneTranscriptTitle, body: (txt as NSString).lastPathComponent)
            } else if let wav = obj["wav"] as? String {
                self.notify(title: L10n.notifyDoneSavedTitle, body: (wav as NSString).lastPathComponent)
            }
            self.updateUI()
        case "error":
            self.receivedErrorEvent = true
            let msg = (obj["message"] as? String) ?? L10n.unknownError
            let code = (obj["code"] as? String) ?? ""
            let saved = (obj["storage_saved"] as? Bool) ?? false
            let retry = obj["retry_command"] as? String
            self.lastErrorStorageSaved = saved
            if code == "postprocess_failed" {
                self.lastErrorBanner = L10n.bannerPostprocessFailed()
                self.lastErrorDetail = retry != nil ? L10n.detailAudioSavedRetry(retry!) : msg
            } else if saved {
                self.lastErrorBanner = "⚠️ \(msg)"
                self.lastErrorDetail = retry != nil ? L10n.detailAudioSavedRetry(retry!) : msg
            } else {
                self.lastErrorBanner = "⚠️ \(msg)"
                self.lastErrorDetail = retry ?? L10n.detailUnexpectedStop(logPath: self.logPath)
            }
            self.appendLog("ERROR[\(code)]: \(msg)")
            self.notify(title: L10n.notifyErrorTitle, body: msg)
            self.updateUI()
        default:
            break
        }
    }

    private func stopRecording() {
        guard let proc = activeProcess, proc.isRunning else { return }
        userRequestedStop = true
        kill(proc.processIdentifier, SIGINT)
    }

    @objc private func onShowWindow() { showWindow() }

    @objc private func onToggleRecord() {
        if state == .idle { startRecording() }
        else if state == .recording { stopRecording() }
    }

    @objc private func onLanguageChanged() {
        if let code = languagePopup.selectedItem?.representedObject as? String {
            selectedLanguage = code
        }
    }

    @objc private func onSpeakerModeChanged() {
        speakerAutoMode = (speakerModeSeg.selectedSegment == 0)
        updateSpeakerControls()
    }

    @objc private func onSpeakerStepperChanged() {
        fixedSpeakerCount = speakerStepper.integerValue
        updateSpeakerControls()
    }

    @objc private func onLiveSttChanged() {
        liveSttEnabled = (liveSttCheck.state == .on)
    }

    @objc private func onAutoCheckChanged() {
        autoProcess = (autoCheck.state == .on)
        updateUI()
    }

    @objc private func onAllowAnyMicChanged() {
        allowAnyMic = (allowAnyMicCheck.state == .on)
        updateUI()
    }

    @objc private func onCopyBusPath() {
        let summaryPath = (busDir as NSString).appendingPathComponent("current-summary.md")
        let pb = NSPasteboard.general
        pb.clearContents()
        if let content = try? String(contentsOfFile: summaryPath, encoding: .utf8), !content.isEmpty {
            pb.setString(content, forType: .string)
            notify(title: L10n.notifyContextCopiedTitle, body: L10n.notifyContextCopiedBody)
        } else {
            pb.setString(summaryPath, forType: .string)
            notify(title: L10n.notifyBusPathCopiedTitle, body: summaryPath)
        }
    }

    @objc private func onOpenLatest() {
        guard let path = latestTxtPath else { return }
        NSWorkspace.shared.open(URL(fileURLWithPath: path))
    }

    @objc private func onOpenFolder() {
        try? FileManager.default.createDirectory(atPath: recordingsDir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(URL(fileURLWithPath: recordingsDir))
    }

    @objc private func onRecheck() {
        lastErrorBanner = nil
        lastErrorDetail = nil
        lastErrorStorageSaved = false
        updateUI()
        checkHardwareAsync()
        scanAndMaybeResumePending(autoStart: false)
    }

    @objc private func onResumePending() {
        guard state == .idle else { return }
        runResumePendingProcess()
    }

    private func scanAndMaybeResumePending(autoStart: Bool) {
        DispatchQueue.global(qos: .utility).async {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: self.cliBin)
            proc.arguments = ["resume-pending", "--recordings-dir", self.recordingsDir, "--dry-run", "--json"]
            proc.environment = self.mergedProcessEnvironment()
            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = FileHandle.nullDevice
            do {
                try proc.run()
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                proc.waitUntilExit()
                if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let count = obj["pending_count"] as? Int {
                    DispatchQueue.main.async {
                        self.pendingResumeCount = count
                        self.updateUI()
                        if count > 0 && autoStart && self.state == .idle {
                            self.notify(title: L10n.notifyResumingTitle, body: L10n.notifyAutoResumingPending(count))
                            self.runResumePendingProcess()
                        }
                    }
                }
            } catch {
                self.appendLog("resume-pending scan error: \(error)")
            }
        }
    }

    private func runResumePendingProcess() {
        guard state == .idle else { return }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: cliBin)
        proc.arguments = ["resume-pending", "--recordings-dir", recordingsDir, "--json"]
        proc.environment = mergedProcessEnvironment(unbuffered: true)
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        state = .processing
        beginSleepPrevention(reason: "MeetingContext resuming pending offline diarization")
        activeProcess = proc
        updateUI()

        errPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            if chunk.isEmpty { handle.readabilityHandler = nil; return }
            if let s = String(data: chunk, encoding: .utf8), !s.isEmpty { self?.appendLog(s) }
        }

        proc.terminationHandler = { [weak self] p in
            let data = outPipe.fileHandleForReading.readDataToEndOfFile()
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.activeProcess = nil
                self.state = .idle
                self.endSleepPrevention()
                self.refreshLatestTranscript()
                if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                    let completed = (obj["completed"] as? [[String: Any]]) ?? []
                    let failed = (obj["failed"] as? [[String: Any]]) ?? []
                    self.pendingResumeCount = failed.count
                    if !completed.isEmpty && failed.isEmpty {
                        self.lastErrorBanner = nil
                        self.lastErrorDetail = nil
                        self.notify(title: L10n.notifyResumeDoneTitle, body: "\(completed.count) session(s) finalized")
                    } else if !failed.isEmpty {
                        self.lastErrorStorageSaved = true
                        self.lastErrorBanner = L10n.bannerPostprocessFailed()
                        self.lastErrorDetail = "\(failed.count) session(s) still pending; audio safely stored."
                    }
                } else if p.terminationStatus != 0 {
                    self.lastErrorStorageSaved = true
                    self.lastErrorBanner = L10n.bannerPostprocessFailed()
                }
                self.updateUI()
            }
        }

        do {
            try proc.run()
        } catch {
            activeProcess = nil
            state = .idle
            endSleepPrevention()
            appendLog("resume-pending run error: \(error)")
            updateUI()
        }
    }

    @objc private func onToggleLoginItem() {
        let fm = FileManager.default
        if fm.fileExists(atPath: launchAgentPath) {
            try? fm.removeItem(atPath: launchAgentPath)
            loginItemMenu.state = .off
        } else {
            let exePath = Bundle.main.executablePath ?? "/Applications/MeetingContext.app/Contents/MacOS/MeetingContext"
            let plistObj: [String: Any] = [
                "Label": launchAgentLabel,
                "ProgramArguments": [exePath],
                "RunAtLoad": true,
            ]
            try? fm.createDirectory(atPath: (launchAgentPath as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
            if let data = try? PropertyListSerialization.data(fromPropertyList: plistObj, format: .xml, options: 0) {
                try? data.write(to: URL(fileURLWithPath: launchAgentPath), options: .atomic)
                loginItemMenu.state = .on
            }
        }
    }

    @objc private func onQuit() { NSApp.terminate(nil) }

    private func refreshLatestTranscript() {
        let fm = FileManager.default
        guard let files = try? fm.contentsOfDirectory(atPath: recordingsDir) else { return }
        let txts = files.filter { $0.hasSuffix(".diarized.txt") }.sorted(by: >)
        if let first = txts.first {
            latestTxtPath = (recordingsDir as NSString).appendingPathComponent(first)
        }
    }

    private func notify(title: String, body: String) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        proc.arguments = [
            "-e", "on run argv",
            "-e", "display notification (item 2 of argv) with title (item 1 of argv)",
            "-e", "end run",
            "--", title, body,
        ]
        try? proc.run()
    }

    private func showAlert(title: String, body: String) {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = body
        alert.alertStyle = .warning
        alert.runModal()
    }

    private func appendLog(_ text: String) {
        let fm = FileManager.default
        if let attrs = try? fm.attributesOfItem(atPath: logPath),
           let size = attrs[.size] as? NSNumber,
           size.int64Value > 5 * 1024 * 1024 {
            let rotated = logPath + ".1"
            try? fm.removeItem(atPath: rotated)
            try? fm.moveItem(atPath: logPath, toPath: rotated)
        }
        let line = "[\(ISO8601DateFormatter().string(from: Date()))] \(text)\n"
        if let data = line.data(using: .utf8) {
            if fm.fileExists(atPath: logPath),
               let fh = FileHandle(forWritingAtPath: logPath) {
                fh.seekToEndOfFile()
                fh.write(data)
                fh.closeFile()
            } else {
                try? data.write(to: URL(fileURLWithPath: logPath))
            }
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = AppDelegate()
app.delegate = delegate
app.run()
