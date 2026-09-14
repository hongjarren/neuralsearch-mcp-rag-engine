-- ============================================================================
-- Enterprise Knowledge Engine: Session & Conversational Memory Schema
-- PostgreSQL DDL for chat_sessions and chat_messages
-- ============================================================================

-- Enable UUID extension if needed
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- 1. chat_sessions Table
-- Stores metadata, title, timestamps, and configuration for conversational sessions.
CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id VARCHAR(64) PRIMARY KEY,
    title VARCHAR(255) DEFAULT 'New Conversation' NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb NOT NULL,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Index for session listing and ordering by recency
CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated_at 
    ON chat_sessions(updated_at DESC);

-- 2. chat_messages Table
-- Stores multi-turn conversational turns (user, assistant, tool, system)
-- including structured tool calls, arguments, and observations as JSONB.
CREATE TABLE IF NOT EXISTS chat_messages (
    id BIGSERIAL PRIMARY KEY,
    session_id VARCHAR(64) NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
    role VARCHAR(32) NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
    content TEXT NOT NULL,
    tool_calls JSONB DEFAULT '[]'::jsonb NOT NULL,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Composite index optimized for fetching a session's latest turns in chronological order
CREATE INDEX IF NOT EXISTS idx_chat_messages_session_id_created_at 
    ON chat_messages(session_id, created_at ASC);

-- GIN index for querying inside tool_calls JSONB (e.g. searching by tool name or arguments)
CREATE INDEX IF NOT EXISTS idx_chat_messages_tool_calls_gin 
    ON chat_messages USING gin (tool_calls);

-- 3. Automatic updated_at Trigger for chat_sessions
CREATE OR REPLACE FUNCTION update_chat_session_timestamp()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trigger_chat_session_updated_at ON chat_sessions;
CREATE TRIGGER trigger_chat_session_updated_at
    BEFORE UPDATE ON chat_sessions
    FOR EACH ROW
    EXECUTE FUNCTION update_chat_session_timestamp();
