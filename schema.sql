CREATE TABLE products (
    product_id TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    category TEXT,
    discounted_price NUMERIC,
    img_link TEXT,
    product_link TEXT,
    rating NUMERIC,
    rating_count INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Add a generated full-text search column
ALTER TABLE products ADD COLUMN fts tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', coalesce(product_name, '')), 'A') ||
    setweight(to_tsvector('english', coalesce(category, '')), 'B')
) STORED;

-- Indices to speed up our search fallbacks
CREATE INDEX products_fts_idx ON products USING GIN (fts);
CREATE INDEX products_category_idx ON products (category);
CREATE INDEX products_rating_count_idx ON products (rating_count DESC);
CREATE INDEX products_created_at_idx ON products (created_at DESC);
