#!/usr/bin/env python3
"""
日本語音声でClaudeと会話するツール
使い方: python voice_claude.py
"""

import os
import sys
import tempfile
import anthropic
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding='utf-8')

load_dotenv()
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write as wav_write
import whisper

SAMPLE_RATE = 16000
CHANNELS = 1
MODEL_SIZE = "base"  # tiny / base / small / medium / large

def load_whisper_model():
    print(f"Whisperモデル({MODEL_SIZE})を読み込み中...")
    model = whisper.load_model(MODEL_SIZE)
    print("完了\n")
    return model

def record_audio():
    """Enterで録音開始、もう一度Enterで停止"""
    frames = []

    def callback(indata, frames_count, time_info, status):
        frames.append(indata.copy())

    print("Enterを押すと録音開始します...")
    input()
    print("録音中... (Enterを押すと停止)")

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS,
                        dtype="float32", callback=callback):
        input()

    print("録音停止\n")

    if not frames:
        return None

    audio = np.concatenate(frames, axis=0).flatten()
    return audio

def transcribe(model, audio):
    """Whisperで日本語文字起こし"""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_path = f.name

    try:
        audio_int16 = (audio * 32767).astype(np.int16)
        wav_write(tmp_path, SAMPLE_RATE, audio_int16)
        result = model.transcribe(tmp_path, language="ja")
        return result["text"].strip()
    finally:
        os.unlink(tmp_path)

def chat_with_claude(client, history, user_message):
    """Claudeと会話"""
    history.append({"role": "user", "content": user_message})

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system="あなたは親切なアシスタントです。日本語で回答してください。",
        messages=history,
    )

    assistant_message = response.content[0].text
    history.append({"role": "assistant", "content": assistant_message})
    return assistant_message

def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("エラー: ANTHROPIC_API_KEY 環境変数が設定されていません")
        print("  export ANTHROPIC_API_KEY='your-api-key'")
        sys.exit(1)

    whisper_model = load_whisper_model()
    claude_client = anthropic.Anthropic(api_key=api_key)
    history = []

    print("=" * 50)
    print("日本語音声Claude チャット")
    print("Enter: 録音開始 / もう一度Enter: 録音停止 / Ctrl+C: 終了")
    print("=" * 50)
    print()

    try:
        while True:
            audio = record_audio()
            if audio is None or len(audio) == 0:
                print("音声が検出されませんでした\n")
                continue

            print("文字起こし中...")
            text = transcribe(whisper_model, audio)

            if not text:
                print("聞き取れませんでした\n")
                continue

            print(f"あなた: {text}\n")
            print("Claudeが回答中...")

            reply = chat_with_claude(claude_client, history, text)
            print(f"Claude: {reply}\n")
            print("-" * 50)

    except KeyboardInterrupt:
        print("\n終了します")

if __name__ == "__main__":
    main()
