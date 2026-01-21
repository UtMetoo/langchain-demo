#!/bin/bash
set -e

# PostgreSQL 数据库初始化脚本 for LangGraph Checkpoint Storage
# 专为 langchain_with_longMemory.py 项目设计
# 适用于 Docker PostgreSQL 容器环境

echo "=== 开始初始化 LangGraph PostgreSQL 数据库 ==="

# 检查必要的环境变量
if [ -z "${POSTGRES_DB:-}" ]; then
    POSTGRES_DB="langgraph_checkpoint_db"
    echo "警告: POSTGRES_DB 未设置，使用默认值: ${POSTGRES_DB}"
fi

if [ -z "${POSTGRES_USER:-}" ]; then
    POSTGRES_USER="postgres"
    echo "警告: POSTGRES_USER 未设置，使用默认值: ${POSTGRES_USER}"
fi

# 首先确保数据库存在
echo "检查/创建数据库: ${POSTGRES_DB}"
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "postgres" -c "CREATE DATABASE ${POSTGRES_DB};" 2>/dev/null || echo "数据库已存在，继续..."

# 创建非 root 用户（如果提供了环境变量）
if [ -n "${POSTGRES_NON_ROOT_USER:-}" ] && [ -n "${POSTGRES_NON_ROOT_PASSWORD:-}" ]; then
    echo "创建非 root 用户: ${POSTGRES_NON_ROOT_USER}"
    psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "postgres" <<SQL
CREATE USER ${POSTGRES_NON_ROOT_USER} WITH PASSWORD '${POSTGRES_NON_ROOT_PASSWORD}';
GRANT ALL PRIVILEGES ON DATABASE ${POSTGRES_DB} TO ${POSTGRES_NON_ROOT_USER};
GRANT CREATE ON SCHEMA public TO ${POSTGRES_NON_ROOT_USER};
SQL
    echo "非 root 用户创建成功"
else
    echo "信息: 未提供非 root 用户环境变量，跳过用户创建"
fi

# 创建数据库表结构
echo "创建数据库表结构..."
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<SQL
-- 启用必要的扩展
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- 表 1: checkpoint_migrations - 迁移版本跟踪表
CREATE TABLE IF NOT EXISTS checkpoint_migrations (
    v INTEGER PRIMARY KEY
);

-- 表 2: checkpoints - 检查点主表
CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint JSONB NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);

-- 表 3: checkpoint_blobs - 二进制大对象存储表
CREATE TABLE IF NOT EXISTS checkpoint_blobs (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL,
    version TEXT NOT NULL,
    type TEXT NOT NULL,
    blob BYTEA,
    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
);

-- 表 4: checkpoint_writes - 写入操作表
CREATE TABLE IF NOT EXISTS checkpoint_writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    blob BYTEA NOT NULL,
    task_path TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);

-- 创建基本索引
CREATE INDEX IF NOT EXISTS checkpoints_thread_id_idx ON checkpoints(thread_id);
CREATE INDEX IF NOT EXISTS checkpoint_blobs_thread_id_idx ON checkpoint_blobs(thread_id);
CREATE INDEX IF NOT EXISTS checkpoint_writes_thread_id_idx ON checkpoint_writes(thread_id);

-- 插入初始迁移版本
INSERT INTO checkpoint_migrations (v)
SELECT generate_series(0, 9)
WHERE NOT EXISTS (SELECT 1 FROM checkpoint_migrations)
ON CONFLICT (v) DO NOTHING;
SQL

# 授予权限给非 root 用户（如果存在）
if [ -n "${POSTGRES_NON_ROOT_USER:-}" ]; then
    echo "授予权限给用户: ${POSTGRES_NON_ROOT_USER}"
    psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<SQL
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO ${POSTGRES_NON_ROOT_USER};
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO ${POSTGRES_NON_ROOT_USER};
GRANT ALL PRIVILEGES ON ALL FUNCTIONS IN SCHEMA public TO ${POSTGRES_NON_ROOT_USER};
SQL
fi

echo "=== 数据库初始化完成 ==="
echo "数据库名: ${POSTGRES_DB}"
echo "主用户: ${POSTGRES_USER}"
if [ -n "${POSTGRES_NON_ROOT_USER:-}" ]; then
    echo "非 root 用户: ${POSTGRES_NON_ROOT_USER}"
fi
echo ""
echo "表结构已创建:"
psql -v ON_ERROR_STOP=0 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" -c "\dt"
echo ""
echo "数据统计:"
psql -v ON_ERROR_STOP=0 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<SQL
SELECT 'checkpoint_migrations' as table_name, COUNT(*) as row_count FROM checkpoint_migrations
UNION ALL
SELECT 'checkpoints', COUNT(*) FROM checkpoints
UNION ALL
SELECT 'checkpoint_blobs', COUNT(*) FROM checkpoint_blobs
UNION ALL
SELECT 'checkpoint_writes', COUNT(*) FROM checkpoint_writes
ORDER BY table_name;
SQL