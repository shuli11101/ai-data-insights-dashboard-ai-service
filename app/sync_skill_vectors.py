"""从 MySQL 整理标准技能及其关联标签，使用本地 BGE 生成技能向量。"""

import os
import unicodedata

import pymysql
from dotenv import load_dotenv

from app.services.job_vectors import encode
from app.services.skill_vectors import skill_collection

BATCH_SIZE = 100


def clean_text(text: str | None) -> str:
    """统一兼容字符和多余空白，保留 C++、C# 等技能名中的符号。"""
    # 空值按空字符串处理，并将“爬⾍”这样的兼容写法统一为“爬虫”。
    text = unicodedata.normalize("NFKC", text or "")
    # 去掉首尾空白，将词语之间连续的空格、换行或制表符合并为一个空格。
    return " ".join(text.split())


def load_skills(connection) -> dict:
    """按技能编码合并标签。关联标签只作为检索线索，未必是同义词。"""
    # 从标准技能表出发，用左连接保留没有匹配标签的技能。
    with connection.cursor() as cursor:
        cursor.execute("""
            SELECT s.code, s.name, s.ai_description, t.tag
            FROM skill_dict s
            LEFT JOIN tag_skill_map t ON t.skill_code = s.code
            ORDER BY s.code, BINARY t.tag
        """)
        # 同一技能可能对应多行标签，名称和描述只需保留一次。
        rows = cursor.fetchall()

    # skills 按编码保存最终结果，seen 为每个技能单独记录已出现的词。
    skills = {}
    seen = {}
    for code, name, description, tag in rows:
        # 跳过缺少编码或有效名称的记录，避免不同技能被合并到同一个空键下。
        name = clean_text(name)
        if not code or not name:
            continue

        # 先保留标准技能，即使没有关联标签也能进入词库。
        if code not in skills:
            skills[code] = {"name": name, "description": clean_text(description), "tags": []}
            # 先把标准名称放入去重集合，防止它再次出现在自己的标签列表中。
            seen[code] = {name.casefold()}

        # 忽略空标签，比较时不区分大小写，保存时保留原来的大小写。
        tag = clean_text(tag)
        if tag and tag.casefold() not in seen[code]:
            skills[code]["tags"].append(tag)
            seen[code].add(tag.casefold())
    return skills


def skill_text(skill: dict) -> str:
    """将名称、标签和技能描述拼成编码与存储共用的文本。"""
    text = "、".join([skill["name"]] + skill["tags"])
    # 新技能可能还没生成描述，此时保留原来的文本格式。
    description = skill.get("description")
    if description:
        text += "。" + description
    return text


def encode_skills(skills: dict) -> dict[str, list[float]]:
    """每个技能生成一个向量，用技能编码作为字典的键。"""
    # 空词库直接返回，避免无意义地加载模型。
    if not skills:
        return {}

    # 标准名放在最前面，没有标签时只使用标准名。
    texts = {}
    for code, skill in skills.items():
        texts[code] = skill_text(skill)

    # 复用 JD 编码器的分批处理。按输入顺序配对，数量不一致时立即报错。
    vectors = encode(list(texts.values()))
    return dict(zip(texts.keys(), vectors, strict=True))


def sync_skills(skills: dict, index) -> tuple[int, int]:
    """按技能编码同步完整词库，返回写入数量和删除数量。"""
    # 防止误连空库时清空已有的技能索引。
    if not skills:
        raise ValueError("源词库为空，已停止同步")

    # 只读已有文本即可判断变更，无需下载全部向量。
    existing = index.get(include=["documents"])
    old_texts = dict(zip(existing["ids"], existing["documents"], strict=True))
    changed = {}
    for code, skill in skills.items():
        if old_texts.get(code) != skill_text(skill):
            changed[code] = skill

    # upsert 按编码新增或覆盖，失败后重新执行可以接着同步。
    codes = list(changed)
    for start in range(0, len(codes), BATCH_SIZE):
        batch = codes[start:start + BATCH_SIZE]
        vectors = encode_skills({code: changed[code] for code in batch})
        index.upsert(
            ids=batch,
            embeddings=[vectors[code] for code in batch],
            documents=[skill_text(changed[code]) for code in batch],
            metadatas=[{"name": changed[code]["name"]} for code in batch],
        )

    # 新数据全部写入成功后，再清理源词库中已经移除的编码。
    stale = sorted(old_texts.keys() - skills.keys())
    for start in range(0, len(stale), BATCH_SIZE):
        index.delete(ids=stale[start:start + BATCH_SIZE])
    return len(changed), len(stale)


def main() -> None:
    """读取技能并同步到独立的 Chroma 集合。"""
    # 从 .env 加载本地配置，与 JD 同步脚本共用 MYSQL_ 开头的环境变量。
    load_dotenv()
    # 建立 MySQL 连接，读取技能及标签后自动关闭连接。
    with pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.environ["MYSQL_USERNAME"],
        password=os.environ["MYSQL_PASSWORD"],
        database=os.getenv("MYSQL_DATABASE", "recruitment_dashboard"),
        charset="utf8mb4",
    ) as connection:
        skills = load_skills(connection)

    # 汇总各技能去重后的关联标签数量，标准名称不计入标签数。
    tag_count = sum(len(skill["tags"]) for skill in skills.values())
    print(f"标准技能：{len(skills)}，关联标签：{tag_count}")
    # 打印前三条技能，方便核对名称和标签是否正确合并。
    for skill in list(skills.values())[:3]:
        print(skill)

    # 数据库连接已关闭，向量同步期间不占用 MySQL 连接。
    index = skill_collection()
    updated, removed = sync_skills(skills, index)
    print(f"写入：{updated}，删除：{removed}，集合总数：{index.count()}")


# 直接运行脚本时执行 main，其他模块导入清洗函数时不会连接数据库。
if __name__ == "__main__":
    main()
