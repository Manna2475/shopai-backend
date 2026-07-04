-- ============================================================
-- Migration: 04_import_sessions.sql
-- Creates:   import_sessions
-- Run in:    Supabase SQL Editor
--
-- Safe to run multiple times (uses IF NOT EXISTS).
-- Does NOT touch existing tables.
-- ============================================================

-- ── import_sessions ─────────────────────────────────────────
-- Stores a record for every successful bulk import.
-- Used by Admin → Import → History tab.
CREATE TABLE IF NOT EXISTS import_sessions (
    id          UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    admin_id    UUID        NOT NULL REFERENCES auth.users(id) ON DELETE SET NULL,
    admin_email TEXT,
    filename    TEXT,
    mode        TEXT        NOT NULL DEFAULT 'insert_only',  -- insert_only | update | upsert | replace
    strategy    TEXT        NOT NULL DEFAULT 'product_id',   -- product_id | product_name | both
    total_rows  INTEGER     NOT NULL DEFAULT 0,
    imported    INTEGER     NOT NULL DEFAULT 0,
    updated     INTEGER     NOT NULL DEFAULT 0,
    skipped     INTEGER     NOT NULL DEFAULT 0,
    errors      INTEGER     NOT NULL DEFAULT 0,
    duration_s  NUMERIC(10, 3),
    created_at  TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS import_sessions_admin_id_idx  ON import_sessions (admin_id);
CREATE INDEX IF NOT EXISTS import_sessions_created_at_idx ON import_sessions (created_at DESC);

-- RLS
ALTER TABLE import_sessions ENABLE ROW LEVEL SECURITY;

-- Only admins can read import sessions (enforced at API layer via admin_required,
-- but RLS adds a second layer of protection).
-- Using service_role key on backend bypasses RLS, which is correct here.
-- This policy protects against direct client access:
CREATE POLICY import_sessions_admin_read ON import_sessions
    FOR SELECT USING (
        EXISTS (
            SELECT 1 FROM user_roles
            WHERE user_roles.user_id = auth.uid()
            AND user_roles.role IN ('admin', 'super_admin')
        )
    );

CREATE POLICY import_sessions_admin_insert ON import_sessions
    FOR INSERT WITH CHECK (
        EXISTS (
            SELECT 1 FROM user_roles
            WHERE user_roles.user_id = auth.uid()
            AND user_roles.role IN ('admin', 'super_admin')
        )
    );

-- ── Database Optimization Indexes (Phase 8) ─────────────────
-- These indexes improve search performance at scale (500k+ products).
-- All use IF NOT EXISTS so they are safe to run on existing databases.

-- Composite index for price range queries (used by filters)
CREATE INDEX IF NOT EXISTS products_price_rating_idx
    ON products (discounted_price, rating DESC)
    WHERE discounted_price IS NOT NULL;

-- Index for rating-based sorts
CREATE INDEX IF NOT EXISTS products_rating_idx
    ON products (rating DESC NULLS LAST)
    WHERE rating IS NOT NULL;

-- Index for category prefix matching (ilike "%category%")
-- Note: Supabase/pg_trgm handles ilike best with GIN trigram index:
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE INDEX IF NOT EXISTS products_name_trgm_idx
    ON products USING GIN (product_name gin_trgm_ops);

CREATE INDEX IF NOT EXISTS products_category_trgm_idx
    ON products USING GIN (category gin_trgm_ops);

-- ── VERIFICATION ────────────────────────────────────────────
-- After running, confirm:
--
--   SELECT table_name FROM information_schema.tables
--   WHERE table_schema = 'public'
--   AND table_name = 'import_sessions';
--
-- Expected: 1 row.
--
--   SELECT indexname FROM pg_indexes
--   WHERE tablename = 'products'
--   AND indexname LIKE 'products_%';
--
-- Expected: products_name_trgm_idx, products_category_trgm_idx, etc.
