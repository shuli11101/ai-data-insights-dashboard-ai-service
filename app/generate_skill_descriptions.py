"""默认预览一批技能描述，使用 --save 保存一批，追加 --all 处理全部缺失项。"""

import argparse
import asyncio
import json
import os

import pymysql
from dotenv import load_dotenv

from app.services.llm import complete_chat
from app.sync_skill_vectors import clean_text

# 每次只向模型发送一批，限制单次输出长度。
BATCH_SIZE = 10


def connect_mysql():
    """读取和保存共用同一套数据库配置。"""
    load_dotenv()
    return pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.environ["MYSQL_USERNAME"],
        password=os.environ["MYSQL_PASSWORD"],
        database=os.getenv("MYSQL_DATABASE", "recruitment_dashboard"),
        charset="utf8mb4",
    )


def load_batch() -> dict[str, str]:
    """每次从缺失描述的技能中取第一批，已提交的记录会自动跳过。"""
    with connect_mysql() as connection, connection.cursor() as cursor:
        cursor.execute("""
            SELECT code, name FROM skill_dict
            WHERE ai_description IS NULL
            ORDER BY code LIMIT %s
        """, (BATCH_SIZE,))
        return {code: clean_text(name) for code, name in cursor}


async def generate_descriptions(samples: dict[str, str]) -> dict[str, str]:
    """一次生成整组描述，用技能编码匹配结果，避免依赖返回顺序。"""
    # 用具体任务连接日常说法和专业术语，方便匹配没有直接说出技能名的提问。
    prompt = (
        "输入是技能编码和技能名。为每个技能写一段约40到80字的中文描述，用于岗位语义检索。"
        "先用不了解该术语的求职者也会说的话描述核心功能，再举一两个典型工作场景，"
        "说清对什么做什么、得到什么结果。只把确实同义的名称当作别称，"
        "相关技术、下属领域或岗位只能作为应用举例，不能当作同义词。"
        "避免堆砌关键词、编造岗位要求或用提升效率等空泛表述收尾。"
        "只返回JSON对象，键为原技能编码，值为描述字符串，不要Markdown。"
    )
    reply = await complete_chat([
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(samples, ensure_ascii=False)},
    ])

    # 拒绝缺项、多项、空描述和超过数据库字段长度的结果。
    descriptions = json.loads(reply)
    if not isinstance(descriptions, dict) or descriptions.keys() != samples.keys():
        raise ValueError("返回的技能编码与输入不一致")
    for code, text in descriptions.items():
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 500:
            raise ValueError(f"{code} 的描述格式或长度不正确")
        descriptions[code] = text.strip()
    return descriptions


def save_descriptions(connection, descriptions: dict[str, str]) -> int:
    """按技能编码写入描述，整批成功后提交，返回实际更新行数。"""
    # 生成期间其他人可能已补充描述，写入时再次检查，避免覆盖。
    sql = """
        UPDATE skill_dict SET ai_description = %s
        WHERE code = %s AND ai_description IS NULL
    """
    try:
        with connection.cursor() as cursor:
            rows = [(text, code) for code, text in descriptions.items()]
            updated = cursor.executemany(sql, rows)
        connection.commit()
        return updated or 0
    except Exception:
        # 任意一条写入失败，撤销本批尚未提交的修改。
        connection.rollback()
        raise


async def main() -> None:
    """默认只预览，指定 --save 时才重新连接数据库保存。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="将生成的描述写入 MySQL")
    parser.add_argument("--all", action="store_true", help="配合 --save 持续处理所有缺失项")
    args = parser.parse_args()
    if args.all and not args.save:
        parser.error("--all 需要配合 --save 使用")

    # 每批独立提交。失败时停止，重新运行会从未提交的技能继续。
    total = 0
    while True:
        samples = load_batch()
        if not samples:
            print(f"没有待生成的技能，本次共保存 {total} 条。")
            return
        descriptions = await generate_descriptions(samples)
        for code, name in samples.items():
            print(code, name, descriptions[code])

        # 预览不会改变查询结果，因此只展示一批就退出。
        if not args.save:
            return
        with connect_mysql() as connection:
            updated = save_descriptions(connection, descriptions)
        total += updated
        print(f"本批保存 {updated} 条，本次累计 {total} 条。", flush=True)
        if not args.all:
            return


# 直接运行模块时才访问数据库和模型。
if __name__ == "__main__":
    asyncio.run(main())
