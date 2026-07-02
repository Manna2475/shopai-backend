-- ============================================================
-- Migration: 03_personalization_tables.sql
-- Creates: wishlist, recently_viewed, search_history
-- Run in: Supabase SQL Editor
--
-- Safe to run multiple times (uses IF NOT EXISTS).
-- Does NOT touch existing tables (products, user_roles, etc.)
-- ============================================================


-- ============================================================
-- TABLE: wishlist
--
-- Columns used by the backend:
--   id, user_id, product_id, created_at
--
-- Constraints:
--   UNIQUE (user_id, product_id)  — used by upsert on_conflict
--   FK → products.product_id
-- ============================================================
CREATE TABLE IF NOT EXISTS wishlist (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    product_id  TEXT NOT NULL REFERENCES products(product_id) ON DELETE CASCADE,
    created_at  TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    UNIQUE (user_id, product_id)
);

CREATE INDEX IF NOT EXISTS wishlist_user_id_idx  ON wishlist (user_id);
CREATE INDEX IF NOT EXISTS wishlist_created_at_idx ON wishlist (created_at DESC);


-- ============================================================
-- TABLE: recently_viewed
--
-- Columns used by the backend:
--   id, user_id, product_id, viewed_at
--
-- Constraints:
--   UNIQUE (user_id, product_id)  — used by upsert on_conflict
--   FK → products.product_id
--
-- The backend upserts on (user_id, product_id) to update
-- viewed_at instead of creating duplicate rows.
-- ============================================================
CREATE TABLE IF NOT EXISTS recently_viewed (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    product_id  TEXT NOT NULL REFERENCES products(product_id) ON DELETE CASCADE,
    viewed_at   TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    UNIQUE (user_id, product_id)
);

CREATE INDEX IF NOT EXISTS recently_viewed_user_id_idx  ON recently_viewed (user_id);
CREATE INDEX IF NOT EXISTS recently_viewed_viewed_at_idx ON recently_viewed (viewed_at DESC);


-- ============================================================
-- TABLE: search_history
--
-- Columns used by the backend:
--   id, user_id, search_query, results_count, searched_at
--
-- Constraints:
--   UNIQUE (user_id, search_query)  — used by upsert on_conflict
--   No FK to products (it stores keyword strings)
-- ============================================================
CREATE TABLE IF NOT EXISTS search_history (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id       UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    search_query  TEXT NOT NULL,
    results_count INTEGER NOT NULL DEFAULT 0,
    searched_at   TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    UNIQUE (user_id, search_query)
);

CREATE INDEX IF NOT EXISTS search_history_user_id_idx    ON search_history (user_id);
CREATE INDEX IF NOT EXISTS search_history_searched_at_idx ON search_history (searched_at DESC);


-- ============================================================
-- ROW LEVEL SECURITY
-- Each user can only read and write their own rows.
-- ============================================================

-- wishlist
ALTER TABLE wishlist ENABLE ROW LEVEL SECURITY;

CREATE POLICY wishlist_user_select ON wishlist
    FOR SELECT USING (auth.uid() = user_id);

CREATE POLICY wishlist_user_insert ON wishlist
    FOR INSERT WITH CHECK (auth.uid() = user_id);

CREATE POLICY wishlist_user_delete ON wishlist
    FOR DELETE USING (auth.uid() = user_id);


-- recently_viewed
ALTER TABLE recently_viewed ENABLE ROW LEVEL SECURITY;

CREATE POLICY recently_viewed_user_select ON recently_viewed
    FOR SELECT USING (auth.uid() = user_id);

CREATE POLICY recently_viewed_user_insert ON recently_viewed
    FOR INSERT WITH CHECK (auth.uid() = user_id);

CREATE POLICY recently_viewed_user_update ON recently_viewed
    FOR UPDATE USING (auth.uid() = user_id);

CREATE POLICY recently_viewed_user_delete ON recently_viewed
    FOR DELETE USING (auth.uid() = user_id);


-- search_history
ALTER TABLE search_history ENABLE ROW LEVEL SECURITY;

CREATE POLICY search_history_user_select ON search_history
    FOR SELECT USING (auth.uid() = user_id);

CREATE POLICY search_history_user_insert ON search_history
    FOR INSERT WITH CHECK (auth.uid() = user_id);

CREATE POLICY search_history_user_update ON search_history
    FOR UPDATE USING (auth.uid() = user_id);

CREATE POLICY search_history_user_delete ON search_history
    FOR DELETE USING (auth.uid() = user_id);


-- ============================================================
-- VERIFICATION
-- After running, confirm the tables exist:
--
--   SELECT table_name FROM information_schema.tables
--   WHERE table_schema = 'public'
--   AND table_name IN ('wishlist', 'recently_viewed', 'search_history');
--
-- Expected: 3 rows returned.
-- ============================================================
