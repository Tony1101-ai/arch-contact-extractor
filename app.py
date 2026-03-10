import json
import re
import subprocess
import pandas as pd
from langchain_core.tools import tool
from langchain.agents import create_agent
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
from langchain_openai import ChatOpenAI
import os
import warnings
import gradio as gr

warnings.filterwarnings("ignore")

# 自动安装浏览器内核
def install_browser():
    print("正在安装 Playwright 浏览器内核...")
    try:
        subprocess.run(["python3", "-m", "playwright", "install", "chrome"], check=True)
        subprocess.run(["python3", "-m", "playwright", "install-deps"], check=True)
        print("浏览器安装成功！")
    except Exception as e:
        print(f"安装浏览器时出错: {e}")

install_browser()

client = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.environ.get("OPENAI_API_KEY"),
    base_url=os.environ.get("OPENAI_BASE_URL")
)

@tool
async def scrape_website_tool(url: str) -> str:
    """当需要获取某个网页的内容时使用这个工具"""
    browser_config = BrowserConfig(
        browser_type="chrome",
        headless=True,
        verbose=True
    )
    run_config = CrawlerRunConfig(cache_mode="bypass")

    async with AsyncWebCrawler(config=browser_config) as crawler:
        result = await crawler.arun(url=url, config=run_config)
        return result.markdown[:8000]

tools = [scrape_website_tool]

agent = create_agent(
    model=client,
    tools=tools,
    system_prompt="你是一个建筑与设计行业的专业信息提取助手。"
)

async def extract_contact(URL, KEY_WORDS):
    # 修改点 1：增强 Prompt，加入新增字段的要求
    prompt_content = f"""
    请从 {URL} 提取联系人及事务所信息。只返回 **第一条联系人信息**，并严格以 JSON 格式输出。
    
    必须包含以下字段：
    - Website: 网站url
    - Studio name: 公司名称
    - Contact person name: 联系人姓名
    - Contact person role: 联系人职位
    - Contact person Email: 联系人邮箱
    - Company Email: 公司主邮箱
    - Company Phone: 公司电话
    - Country: 国家
    - City: 城市
    - Address: 街道地址
    - Other Locations: 该事务所在哪些其他城市设有办公室或业务据点（如有多个请用逗号分隔）
    - Market Positioning: 目标市场定位（标注：低端 / 中端 / 高端 的英文）
    - Additional Emails: 额外找到的其他相关电子邮箱地址（其他联系人或者其他分公司的邮箱，最好再找5个，能够标明出处）
    - Additional Phones: 额外找到的其他相关电话号码（其他联系人或者其他分公司的邮箱，最好再找5个，能够标明出处）
    - Confidence Level: AI 生成信息的置信度（0-100%），并用英文简述评估理由，如果具体是哪一列不确定，也可表明
    - Extracted sentences: 网站中包含{KEY_WORDS}的完整句子
    - Generated sentence for outreach email: 个性化开发信句子，结构如下:
      "We looked at your work and were particularly interested in your approach to ... , an approach that aligns closely with our values."

    请严格确保数据准确性，如果不确定请注明或留空。
    """

    result = await agent.ainvoke({
        "messages": [{"role": "user", "content": prompt_content}]
    })
    
    text = result["messages"][-1].content
    match = re.search(r"\{.*\}", text, re.S)

    if not match:
        return None

    json_str = match.group()
    data = json.loads(json_str)

    # 生成DataFrame
    df = pd.DataFrame([data])

    # 保存Excel
    file_path = "contacts.xlsx"
    df.to_excel(file_path, index=False)

    return df, file_path

# Gradio界面
demo = gr.Interface(
    fn=extract_contact,
    inputs=[
        gr.Textbox(label="Website URL", value="https://www.snohetta.com"),
        gr.Textbox(label="Keyword", value="sustainability")
    ],
    outputs=[
    gr.Dataframe(label="Extracted Result"),
    gr.File(label="Download Excel")],
    title="Architecture Studio Contact Extractor",
    flagging_mode="never" 
)

demo.launch()