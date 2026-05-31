# Voice Chat Claude

日本語音声でClaude AIとリアルタイム会話するツール。マイクで話しかけると、音声認識 → Claude応答 → 音声読み上げまで自動で行う。

## Demo

```
$ python voice_claude.py

Whisperモデル(base)を読み込み中...完了

🎤 話しかけてください（Ctrl+Cで終了）
> 今日の天気はどうですか？
🤖 今日は晴れの予報です。気温は...
```

## Architecture

```
マイク入力 → Whisper(音声認識) → Claude API(応答生成) → 音声読み上げ
```

## Tech Stack

- Python 3.12
- Anthropic Claude API — 応答生成
- OpenAI Whisper — 日本語音声認識（ローカル実行）
- sounddevice / scipy — 音声入出力

## Setup

```bash
pip install -r requirements.txt
echo "ANTHROPIC_API_KEY=your_key" > .env
python voice_claude.py
```

## Author

佐藤雅俊 — [Portfolio](https://masatoshi-sato-official.vercel.app/)
