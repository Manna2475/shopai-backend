-- Phase 6: Admin Dashboard
-- Migration: 02_admin.sql
-- Run in Supabase SQL Editor BEFORE deploying the backend.
-- This migration does NOT modify any existing tables.

-- ============================================================
-- TABLE: user_roles
-- Stores the role for each user. Future-proof role column.
-- ============================================================
CREATE TABLE IF NOT EXISTS user_roles (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    role            TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin', 'super_admin')),
    created_at      TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    UNIQUE (user_id)
);

-- Index for fast role lookups by user_id
CREATE INDEX IF NOT EXISTS user_roles_user_id_idx ON user_roles (user_id);

-- ============================================================
-- TABLE: audit_logs
-- Records every significant admin action.
-- ============================================================
CREATE TABLE IF NOT EXISTS audit_logs (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    admin_id    UUID NOT NULL REFERENCES auth.users(id) ON DELETE SET NULL,
    admin_email TEXT,
    action      TEXT NOT NULL,
    target_type TEXT,               -- 'product', 'category', 'import', 'auth', etc.
    target_id   TEXT,               -- product_id or category name etc.
    metadata    JSONB,              -- extra info (e.g. old/new values, row counts)
    ip_address  TEXT,               -- NULL if not available
    user_agent  TEXT,               -- NULL if not available
    created_at  TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Index for fast admin-specific queries
CREATE INDEX IF NOT EXISTS audit_logs_admin_id_idx ON audit_logs (admin_id);
CREATE INDEX IF NOT EXISTS audit_logs_created_at_idx ON audit_logs (created_at DESC);

-- ============================================================
-- TABLE: model_metadata
-- Stores retrain timestamps and model version info.
-- ============================================================
CREATE TABLE IF NOT EXISTS model_metadata (
    id              SERIAL PRIMARY KEY,
    model_name      TEXT NOT NULL DEFAULT 'svd_model',
    model_version   TEXT,
    last_trained_at TIMESTAMP WITH TIME ZONE,
    notes           TEXT,
    created_at      TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Insert a placeholder row so the admin panel can always read it.
INSERT INTO model_metadata (model_name, model_version, last_trained_at, notes)
VALUES ('svd_model', NULL, NULL, 'Manual training required. Run train_model.py on the server.')
ON CONFLICT DO NOTHING;

-- ============================================================
-- ROW LEVEL SECURITY
-- ============================================================

-- user_roles: users can only see their own role.
ALTER TABLE user_roles ENABLE ROW LEVEL SECURITY;

CREATE POLICY user_roles_self_read ON user_roles
    FOR SELECT USING (auth.uid() = user_id);

-- Admins can read all roles (service-key bypasses RLS by default,
-- but we add this for completeness with anon/user keys).
CREATE POLICY user_roles_admin_read ON user_roles
    FOR ALL USING (
        EXISTS (
            SELECT 1 FROM user_roles ur
            WHERE ur.user_id = auth.uid()
            AND ur.role IN ('admin', 'super_admin')
        )
    );

-- audit_logs: only admins can read
ALTER TABLE audit_logs ENABLE ROW LEVEL SECURITY;

CREATE POLICY audit_logs_admin_read ON audit_logs
    FOR ALL USING (
        EXISTS (
            SELECT 1 FROM user_roles ur
            WHERE ur.user_id = auth.uid()
            AND ur.role IN ('admin', 'super_admin')
        )
    );

-- model_metadata: only admins can read/write
ALTER TABLE model_metadata ENABLE ROW LEVEL SECURITY;

CREATE POLICY model_metadata_admin_read ON model_metadata
    FOR ALL USING (
        EXISTS (
            SELECT 1 FROM user_roles ur
            WHERE ur.user_id = auth.uid()
            AND ur.role IN ('admin', 'super_admin')
        )
    );

-- ============================================================
-- HOW TO CREATE YOUR FIRST ADMIN USER
-- ============================================================
-- 1. Sign up normally at your app's /signup page.
-- 2. In Supabase Dashboard → Authentication → Users, find the user and copy their UUID.
-- 3. Run the following in the SQL Editor (replace the UUID):
--
--    INSERT INTO user_roles (user_id, role)
--    VALUES ('<paste-user-uuid-here>', 'admin');
--
-- The user can now access /admin. No code changes needed.
-- ============================================================
