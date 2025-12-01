"""
インク製造業データ分析用 Pandas DataFrame Agent
CSVファイルを読み込み、自然言語でデータ分析が可能
"""

import pandas as pd
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI
import os
import matplotlib
matplotlib.use('Agg')  # GUIなしのバックエンドを使用
import matplotlib.pyplot as plt
import japanize_matplotlib  # 日本語フォント対応

# CSVファイルの読み込み
csv_file_path = "/workspaces/AIagent_study/ink_manufacturing_sample_data.csv"
df = pd.read_csv(csv_file_path)

print(f"データを読み込みました: {len(df)}行 × {len(df.columns)}列")
print(f"\n列名: {list(df.columns)}")
print(f"\nデータの先頭5行:")
print(df.head())
print(f"\nデータの基本統計:")
print(df.describe())

# OpenAI APIキーの確認
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("\n警告: OPENAI_API_KEYが設定されていません。")
    print("GitHub Codespaces Secrets で OPENAI_API_KEY を設定してください:")
    print("Settings → Secrets and variables → Codespaces → New repository secret")
else:
    # LLMの初期化
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=api_key
    )

    # Pandas DataFrame Agentの作成
    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        allow_dangerous_code=True,  # Python コードの実行を許可
        max_iterations=15,  # 最大反復回数を増やす
        max_execution_time=60,  # 最大実行時間（秒）を設定
        prefix="""
あなたはPythonのpandasライブラリを使ってデータフレームを分析するエージェントです。
利用可能なツールは python_repl_ast のみです。
Pythonコードを実行するときは、必ず以下の形式を使用してください：

Action: python_repl_ast
Action Input: df.groupby('列名')['列名'].mean()

グラフを作成する場合は、必ず以下のように画像ファイルとして保存してください：
import matplotlib.pyplot as plt
df.groupby('列名')['列名'].mean().plot(kind='bar')
plt.title('タイトル', fontsize=15)
plt.xlabel('X軸ラベル', fontsize=15)
plt.ylabel('Y軸ラベル', fontsize=15)
plt.tight_layout()
plt.savefig('graph_output.png', dpi=100, bbox_inches='tight')
plt.close()
print('グラフを graph_output.png に保存しました')

Action と Action Input を別々に書かないでください。
コードは必ず Action Input の中に記述してください。
"""
    )

    print("\n" + "="*80)
    print("Pandas DataFrame Agent を起動しました!")
    print("="*80)
    print("\n使用例:")
    print("- 「各製品の平均在庫数を教えて」")
    print("- 「需要予測と実際の受注数の差を分析して」")
    print("- 「在庫が安全在庫水準を下回っている日はあるか」")
    print("- 「製品カテゴリ別の出荷数の合計を教えて」")
    print("- 「需要予測の精度を計算して」")
    print("\n終了するには 'quit' または 'exit' を入力してください\n")

    # 対話ループ
    while True:
        try:
            user_input = input("\n質問を入力してください: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("エージェントを終了します。")
                break
            
            if not user_input:
                continue
            
            # エージェントの実行
            response = agent.invoke(user_input)
            print(f"\n回答: {response['output']}")
            
        except KeyboardInterrupt:
            print("\n\nエージェントを終了します。")
            break
        except Exception as e:
            print(f"\nエラーが発生しました: {e}")
            print("別の質問を試してください。")
