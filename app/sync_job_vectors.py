"""读取 MySQL 的岗位正文，增量更新独立 Chroma 集合。"""

import hashlib
import json
import os

from app.services.job_vectors import collection, encode

BATCH_SIZE = 100
CHUNK_SIZE = 350
CHUNK_STRIDE = 300


def chunks(jd: str) -> list[str]:
    """保留少量重叠，让分段边界附近的要求仍有上下文。"""
    return [
        jd[start:start + CHUNK_SIZE].strip()
        for start in range(0, max(1, len(jd) - CHUNK_SIZE + CHUNK_STRIDE), CHUNK_STRIDE)
    ]


def sync(connection, index) -> tuple[int, int]:
    # 只读取索引元数据。先完成全部读取与更新，再删除已经不存在的片段。
    existing = index.get(include=["metadatas"])
    fingerprints = dict(zip(existing["ids"], existing["metadatas"], strict=True))
    stale_ids = set(fingerprints)
    updated = 0
    last_id = 0
    with connection.cursor() as cursor:
        cursor.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY")
        while True:
            cursor.execute(
                """SELECT id, city, job_name, jd FROM job_positions_v2
                   WHERE id > %s AND NULLIF(TRIM(jd), '') IS NOT NULL
                   ORDER BY id LIMIT %s""",
                (last_id, BATCH_SIZE),
            )
            rows = cursor.fetchall()
            if not rows:
                break
            ids, documents, metadatas, inputs = [], [], [], []
            for job_id, city, title, jd in rows:
                for offset, document in enumerate(chunks(jd)):
                    if not document:
                        continue
                    key = f"{job_id}:{offset}"
                    stale_ids.discard(key)
                    values = json.dumps([city, title, document], ensure_ascii=False).encode()
                    fingerprint = hashlib.sha256(values).hexdigest()
                    if (fingerprints.get(key) or {}).get("fingerprint") == fingerprint:
                        continue
                    ids.append(key)
                    documents.append(document)
                    metadatas.append({"jobId": job_id, "city": city or "", "fingerprint": fingerprint})
                    inputs.append(f"{title or ''}\n{document}")
            for start in range(0, len(ids), BATCH_SIZE):
                end = start + BATCH_SIZE
                index.upsert(ids=ids[start:end], documents=documents[start:end], metadatas=metadatas[start:end],
                             embeddings=encode(inputs[start:end]))
            updated += len(ids)
            last_id = rows[-1][0]
    stale = sorted(stale_ids)
    for start in range(0, len(stale), BATCH_SIZE):
        index.delete(ids=stale[start:start + BATCH_SIZE])
    return updated, len(stale)


def main() -> None:
    import pymysql
    from dotenv import load_dotenv

    load_dotenv()
    with pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.environ["MYSQL_USERNAME"],
        password=os.environ["MYSQL_PASSWORD"],
        database=os.getenv("MYSQL_DATABASE", "recruitment_dashboard"),
        charset="utf8mb4",
    ) as conn:
        updated, removed = sync(conn, collection())
    print(f"JD index updated: {updated}; removed: {removed}")


if __name__ == "__main__":
    main()
