# Render用 FFmpeg変換サーバー

Lovable (`https://videoaudioconverte.lovable.app/`) と連携して動作する、FFmpegバックエンドサーバーです。

## 含まれているファイル
- `Dockerfile`: Python 3.11 + FFmpeg をインストールする設定ファイル
- `requirements.txt`: FastAPI等の必要ライブラリ一覧
- `main.py`: `/convert` エンドポイントを提供するAPI本体（Render無料枠512MB RAM向けの省メモリ設計済み）

## Renderへのデプロイ手順
1. GitHubで新しいリポジトリ（PublicでもPrivateでも可）を作成します。
2. このZIPを解凍した中身の3ファイル（`Dockerfile`, `requirements.txt`, `main.py`）をリポジトリの直下にアップロードします。
3. Renderにログインし、「New +」→「Web Service」を選択します。
4. 作成したGitHubリポジトリを選択します。
5. 設定画面で以下を確認します：
   - **Language / Runtime**: `Docker`（自動選択されます）
   - **Instance Type**: `Free`
6. 「Deploy Web Service」をクリックし、完了後に表示されるURL（`https://〇〇.onrender.com`）をLovableに伝えます。
