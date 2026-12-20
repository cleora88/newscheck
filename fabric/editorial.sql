CREATE TABLE dbo.ArticleReference (
    article_id nvarchar(80) NOT NULL PRIMARY KEY,
    title nvarchar(1000) NOT NULL,
    publication_date date NULL
);

CREATE TABLE dbo.ReviewDecision (
    article_id nvarchar(80) NOT NULL PRIMARY KEY
        REFERENCES dbo.ArticleReference(article_id),
    decision nvarchar(16) NOT NULL
        CHECK (decision IN ('dismissed', 'escalated')),
    reviewed_utc datetime2(3) NOT NULL DEFAULT SYSUTCDATETIME()
);

GO
CREATE VIEW dbo.CuratedReviewSummary AS
SELECT decision, COUNT_BIG(*) AS article_count
FROM dbo.ReviewDecision
GROUP BY decision;
GO

CREATE ROLE project_analyst;
GRANT SELECT ON dbo.CuratedReviewSummary TO project_analyst;

