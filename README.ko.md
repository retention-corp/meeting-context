# meeting-context

[English (README.md)](./README.md) | [아키텍처](./ARCHITECTURE.md) | [에이전트 조립 스킬](./skills/meeting-context/SKILL.md) | [기여 가이드](./CONTRIBUTING.md)

ReSpeaker XVF3800 6채널 공간 오디오와 로컬 성문 기반 실시간 화자분리, 그리고 AI 코딩 에이전트용 임시 실시간 회의 컨텍스트 버스와 stdio MCP 서버입니다.

모든 녹음, 화자 클러스터링, 음성 인식은 MIT 라이선스로 로컬 장비에서 동작합니다. Claude Code, Antigravity, Codex, OpenCode, Cursor 같은 로컬 AI 에이전트가 회의 중 화자별 발화를 바로 읽고 로컬 저장소나 문서와 결합해 답합니다.

## 해결하는 문제

일반 macOS 회의 녹음 앱은 USB 마이크 어레이를 단일 모노 마이크로 처리합니다. 다자간 오프라인 회의실에서는 비슷한 목소리와 짧은 추임새에서 화자가 뒤섞입니다.

`meeting-context`는 네 가지 공백을 메웁니다.

- **공간 정보와 성문의 결합.** ReSpeaker XVF3800의 6채널 오디오 및 25 Hz 음원 방향(DoA) 정보에 Senko CoreML 기반 온디바이스 CAM++ 192차원 성문 임베딩을 결합합니다. 발화자가 이동해 방향 안정도가 떨어지면(`R < 0.65`) 이동 감지 가드가 DoA 가중치를 끄고 성문 전용 모드로 전환합니다. ReSpeaker가 없어도 `--allow-any-mic` 옵션으로 일반 맥 마이크에서 CAM++ 실시간 화자분리를 실행합니다.
- **화자 수 무제한 기본 지원.** 자동 모드(`--speakers 0`)는 6명 상한 없이 2명에서 20명 이상까지 동적으로 화자를 추적합니다. 참석 인원이 확정된 회의에서는 `--speakers N`(`1..30`)으로 상한을 고정합니다.
- **대기 시 0-토큰 멀티 에이전트 버스.** 확정된 발화를 로컬 폴더(`meta.json`, `current.jsonl`, `current-summary.md`)에 기록하고, 필요 시 인증된 HTTP Hub로 미러링합니다. 에이전트 훅은 `status == "live"`이고 최근 60초 이내에 갱신된 경우에만 컨텍스트를 주입합니다. 회의 중이 아닐 때는 0토큰을 소비합니다.
- **2-트랙 품질과 세션별 로컬 영구 저장.** 트랙 1은 회의 중 실시간 자막과 온라인 화자 태그를 제공하면서 모든 회의의 원본 6채널 WAV(`*.wav`), 25 Hz DoA(`*.doa.jsonl`), 실시간 발화 기록(`*.live.jsonl`), 메타데이터(`*.meta.json`)를 녹음 폴더에 영구 저장합니다. 트랙 2는 녹음 종료 뒤 전체 6채널 오디오와 DoA 데이터로 정본 화자분리와 Whisper 전사를 실행하며, `--transcript-json`으로 Soniox·Deepgram·WhisperX 등 외부 고정밀 전사 결과를 사후에 다시 정렬해 강화할 수 있습니다.

## 범위 밖 항목 (Non-goals)

`meeting-context`는 오디오 수집, 화자분리, 실시간 컨텍스트 버스에만 집중합니다. 다음 영역은 의도적으로 다루지 않습니다.

- **PKM 저장소와 위키 데이터베이스 없음.** 장기 노트 DB, 검색 인덱스, 위키 컴파일러를 내장하지 않습니다. 종료 후 생성된 `*.diarized.txt`와 `*.diarized.json` 또는 `live_meeting_read` 출력을 이미 사용 중인 노트나 메모리 도구에 넘기세요.
- **데스크톱 노트 편집기 없음.** 녹음 제어와 실시간 자막 미리보기 창만 제공합니다.
- **클라우드 회의 봇 없음.** Zoom, Google Meet, Microsoft Teams에 원격 봇으로 참가하지 않습니다.

이미 검증된 오픈소스 구성 요소를 다시 만들지 않고 조합합니다.

- [CrispASR](https://github.com/CrispStrobe/CrispASR): `cohere_v2`, `whisper`, `parakeet`, `nemotron`, `qwen3` 백엔드를 지원하는 로컬 스트리밍 음성 인식 엔진
- [Senko](https://github.com/narcotic-sh/senko): Apple Silicon용 CoreML CAM++ 화자 임베딩 및 음성 구간 분할
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp): 회의 종료 후 고정밀 오프라인 전사(`whisper-cli`)
- [ReSpeaker XVF3800](https://github.com/respeaker/reSpeaker_XVF3800_USB_4MIC_ARRAY): 6채널 USB 오디오 및 25 Hz DoA 텔레메트리

회의실 마이크 어레이 없이 온라인 화상회의 노트나 클라우드 봇이 필요하다면 목적에 맞는 오픈소스 도구를 바로 쓰세요.

- [Muesli](https://github.com/Muesli-HQ/muesli): 로컬 macOS 온라인 회의 노트
- [Anarlog](https://github.com/fastrepl/anarlog): 로컬 회의 녹음 및 요약
- [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit): 독립 실행형 실시간 Whisper 스트리밍 서버(`--stt-cmd` 백엔드로도 연동 가능)
- [Vexa](https://github.com/Vexa-ai/vexa): 셀프 호스팅 클라우드 회의 봇

## AI 에이전트로 환경 조립하기

바이너리를 하나씩 수동으로 설치할 필요가 없습니다. Claude Code, Antigravity, Codex, OpenCode, Cursor에 [skills/meeting-context/SKILL.md](./skills/meeting-context/SKILL.md)를 읽히세요.

스킬은 에이전트가 `meeting-context doctor --json`을 먼저 실행해 이미 설치된 도구(`ffmpeg`, `crispasr`, `whisper-cli`, `whisperlivekit`, `muesli-cli`, `anarlog`, `senko`, 오디오 장치)를 확인한 뒤 빠진 요소만 조립하고, MCP와 훅을 연결하고, 실제 오디오로 검증하도록 안내합니다.

에이전트에 바로 붙여 넣을 수 있는 프롬프트 예시:

```text
skills/meeting-context/SKILL.md를 읽고 `meeting-context doctor --json`을 먼저 실행해 줘.
이 머신에 빠진 요소만 조립해서 실시간 화자분리 파이프라인과 meeting-context-mcp를 연결하고, 10초 테스트 녹음으로 동작을 검증해 줘.
```

## 빠른 시작

Apple Silicon macOS 14 이상, Python 3.10 이상 환경 기준입니다.

1. 오디오 및 화자분리 의존성과 함께 패키지를 설치합니다.

```bash
pip install -e ".[audio,diarize]"
```

2. 설치된 하드웨어, 음성 인식 도구, 보완 앱을 점검합니다.

```bash
meeting-context doctor --json
meeting-context check
```

3. 실시간 화자분리, 다국어 자동 감지, 종료 후 정본 정리를 함께 실행합니다.

```bash
meeting-context record --name design-sync --language auto --auto-diarize --transcribe
```

4. ReSpeaker 없이 기본 맥 마이크와 CAM++ 성문으로 녹음합니다.

```bash
meeting-context record --name quick-call --allow-any-mic --language auto
```

5. 기존 녹음 파일을 실시간 파이프라인으로 재생해 지연 시간과 화자 태그를 검증합니다.

```bash
meeting-context replay recording.wav --doa recording.doa.jsonl --language auto
```

## 다국어 지원

실시간 및 오프라인 전사의 기본값은 언어 자동 감지(`--language auto`)입니다. `record`, `diarize`, `replay` 명령에 ISO 639-1 코드(`en`, `ko`, `ja`, `zh`, `de`, `fr`, `es`)를 넘기거나 `~/.config/meeting-context/config.json`의 `"language"` 값을 지정해 언어를 고정할 수 있습니다.

네이티브 macOS 앱(`MeetingContext.app`)은 macOS 시스템 언어에 따라 영어와 한국어를 자동으로 전환합니다(비한국어 시스템 기본값은 영어). `MEETING_CONTEXT_UI_LANG=en` 또는 `MEETING_CONTEXT_UI_LANG=ko` 환경 변수로 UI 언어를 강제할 수 있고, 창 안의 **언어** 드롭다운에서 `자동 (감지)` 또는 특정 전사 언어를 고릅니다.

## 커스텀 STT 어댑터 계약

트랙 1 실시간 음성 인식은 기본적으로 `crispasr`를 사용합니다. `--stt-cmd "<명령>"` 옵션을 넘기면 `WhisperLiveKit`, `mlx-whisper`, `faster-whisper` 또는 직접 만든 스크립트로 교체할 수 있습니다.

어댑터는 표준 유닉스 파이프로 통신합니다.

- **stdin:** 16 kHz 모노 부호 있는 16비트 리틀엔디언(`s16le`) 원시 PCM 바이트 스트림
- **stdout:** UTF-8 JSON Lines(한 줄에 JSON 객체 하나, 즉시 flush)

stdout 이벤트 형식:

```json
{"type": "partial", "utterance_id": 1, "t0": 1.2, "t1": 2.4, "text": "실시간 임시 자막"}
{"type": "final", "utterance_id": 1, "t0": 1.2, "t1": 3.1, "text": "확정된 문장입니다."}
{"type": "silence", "t": 3.8}
```

실행 예시:

```bash
meeting-context record --name sync --language auto --stt-cmd "python3 /path/to/my_stt_adapter.py"
```

10줄짜리 파이썬 래퍼 패턴은 [skills/meeting-context/SKILL.md](./skills/meeting-context/SKILL.md)에 있습니다.

## 네이티브 macOS 앱

로컬에서 `MeetingContext.app`을 빌드하고 서명합니다.

```bash
chmod +x apps/macos/build_app.sh
./apps/macos/build_app.sh
open /Applications/MeetingContext.app
```

`/Applications`를 건드리지 않고 컴파일만 확인하려면 `APP_OUT_DIR=/tmp ./apps/macos/build_app.sh`를 실행합니다.

주요 기능:

- 영어와 한국어 자동 UI 전환 및 창 내 **언어** 선택기(`자동 (감지)`, `English`, `한국어`, `日本語`, `中文`, `Deutsch`, `Français`, `Español`)
- 화자 수 무제한 자동 감지(`자동 감지 (무제한)`) 기본값과 1명에서 30명까지 고정 가능한 스텝퍼
- 실시간 입력 레벨 미터, 클리핑 경고, DoA 각도 표시, 실시간 화자별 자막 미리보기
- 원클릭 실시간 컨텍스트 클립보드 복사 및 최근 정본 전사본 열기
- 하드코딩된 개인 경로 없음. `~/.config/meeting-context/config.json`에서 경로와 Hub 주소를 설정합니다([integrations/config.example.json](./integrations/config.example.json) 참고).

## AI 에이전트 연동

### 독립 실행형 MCP 서버

`meeting-context-mcp`는 외부 의존성 없는 stdio JSON-RPC 서버이며 `live_meeting_status`, `live_meeting_read`, `live_meeting_search`, `live_meeting_rename_speaker` 도구 4개를 제공합니다.

```json
{
  "mcpServers": {
    "meeting-context": {
      "command": "meeting-context-mcp"
    }
  }
}
```

### 대기 시 0-토큰 훅

사용 중인 클라이언트에 맞는 훅 스크립트를 등록합니다.

- Claude Code (`UserPromptSubmit`): [integrations/claude-code-hook.mjs](./integrations/claude-code-hook.mjs)
- Antigravity (`PreInvocation`): [integrations/antigravity-hook.mjs](./integrations/antigravity-hook.mjs)

두 훅 모두 `meta.json`을 확인해 회의가 `live` 상태가 아니거나 마지막 갱신이 `freshness_sec`(기본 60초)를 넘기면 빈 출력을 반환합니다.

### 2대 머신 Hub 구성

회의실 노트북으로 녹음하고 상시 가동 워크스테이션에서 에이전트를 돌릴 때 워크스테이션(예: Tailscale 사설망)에서 Hub를 띄웁니다.

```bash
MEETING_CONTEXT_HUB_TOKEN="replace-with-random-secret" \
  meeting-context hub --host 0.0.0.0 --port 18765
```

녹음 노트북의 `~/.config/meeting-context/config.json`에 `"hub_url": "http://<private-host>:18765"`와 `"hub_token": "replace-with-random-secret"`을 설정합니다. 항상 로컬 버스에 먼저 기록하므로 오프라인 환경에서도 녹음이 끊기지 않으며, 사설망 연결 시 10 ms 이내로 Hub에 미러링합니다.

## 프라이버시 및 라이선스

- **코드 라이선스:** MIT ([LICENSE](./LICENSE)).
- **상업적 이용 가능 모델 원칙:** 기본 및 권장 모델은 상업적 사용이 허용된 라이선스만 채택합니다(Senko CoreML MIT 및 Apache-2.0, Whisper MIT, Cohere Transcribe 2 Nano 및 NVIDIA Nemotron OpenMDW-1.1). 비상업(`CC BY-NC`) 가중치는 지원하지 않습니다.
- **세션 한정 성문:** 화자 클러스터와 체크인 표시 이름은 기본적으로 현재 회의 세션 안에서만 유지됩니다. 오프라인 `--profiles` 옵션을 명시하지 않으면 영구 성문 DB를 저장하지 않습니다.
- **프롬프트 인젝션 경계:** MCP 지침과 훅 헤더는 모든 전사 텍스트를 신뢰할 수 없는 음성 데이터로 표시해 발언 내용이 에이전트 명령으로 실행되지 않게 막습니다.

## 아키텍처와 개발

데이터 계약은 [ARCHITECTURE.md](./ARCHITECTURE.md), 저장소 작업 규칙은 [AGENTS.md](./AGENTS.md), 테스트와 PR 절차는 [CONTRIBUTING.md](./CONTRIBUTING.md)를 확인하세요.

## 녹음 안정성

실시간 화자 임베딩은 별도 프로세스에서 실행됩니다. 모델이 비정상 종료되거나 연결이 끊기거나 응답 시간 제한을 넘으면 해당 세션의 음성 특징 기반 화자 구분을 비활성화하고 WAV 저장, 가능한 경우 DoA 기반 화자 구분 및 실시간 전사를 계속합니다. 오디오 캡처 프로세스 자체의 장애는 여전히 녹음을 중단시킬 수 있습니다. 다음 녹음 시작 시 종료된 프로세스의 정상 WAV 저장 정보를 복구하며, 원본 WAV와 활성 녹음은 수정하지 않습니다. 이전 중단 녹음은 `meeting-context repair`로도 복구할 수 있습니다.

모의 회귀 테스트는 별도 프로세스 종료, PCM 전송 중 멈춤 및 중단 세션 복구를 검증합니다. 실제 장시간 녹음과 네이티브 모델은 별도 하드웨어 검증이 필요합니다.
