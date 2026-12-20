IF OBJECT_ID('dbo.ArticleAssessment','U') IS NULL
CREATE TABLE dbo.ArticleAssessment (
    article_id nvarchar(80) NOT NULL PRIMARY KEY REFERENCES dbo.ArticleReference(article_id),
    decision_score float NOT NULL,
    clickbait_score float NOT NULL CHECK(clickbait_score BETWEEN 0 AND 1),
    priority nvarchar(32) NOT NULL,
    reason nvarchar(200) NOT NULL,
    candidate_count int NOT NULL CHECK(candidate_count BETWEEN 0 AND 3)
);
IF OBJECT_ID('dbo.EvidenceCandidate','U') IS NULL
CREATE TABLE dbo.EvidenceCandidate (
    article_id nvarchar(80) NOT NULL REFERENCES dbo.ArticleReference(article_id),
    evidence_id nvarchar(24) NOT NULL,
    candidate_rank int NOT NULL,
    similarity float NOT NULL,
    claim nvarchar(max) NOT NULL,
    claim_date date NULL,
    published_verdict nvarchar(80) NOT NULL,
    review_url nvarchar(max) NOT NULL,
    PRIMARY KEY(article_id,evidence_id)
);
GO
IF COL_LENGTH('dbo.ArticleAssessment','topic') IS NULL
    ALTER TABLE dbo.ArticleAssessment ADD topic nvarchar(64) NULL;
IF COL_LENGTH('dbo.ArticleAssessment','topic_method') IS NULL
    ALTER TABLE dbo.ArticleAssessment ADD topic_method nvarchar(40) NULL;
GO
CREATE OR ALTER VIEW dbo.CuratedTopicSummary AS
SELECT topic,priority,COUNT_BIG(*) AS article_count
FROM dbo.ArticleAssessment GROUP BY topic,priority;
GO
CREATE OR ALTER VIEW dbo.CuratedQueueSummary AS
SELECT a.priority, COUNT_BIG(*) AS article_count,
       SUM(CASE WHEN a.candidate_count>0 THEN 1 ELSE 0 END) AS articles_with_candidates,
       SUM(CASE WHEN d.article_id IS NULL THEN 1 ELSE 0 END) AS pending_reviews
FROM dbo.ArticleAssessment a
LEFT JOIN dbo.ReviewDecision d ON d.article_id=a.article_id
GROUP BY a.priority;
GO
IF DATABASE_PRINCIPAL_ID('project_ingestor') IS NULL CREATE ROLE project_ingestor;
IF DATABASE_PRINCIPAL_ID('project_reviewer') IS NULL CREATE ROLE project_reviewer;
GRANT SELECT, INSERT, UPDATE ON dbo.ArticleReference TO project_ingestor;
GRANT SELECT, INSERT, UPDATE ON dbo.ArticleAssessment TO project_ingestor;
GRANT SELECT, INSERT, UPDATE ON dbo.EvidenceCandidate TO project_ingestor;
GRANT SELECT ON dbo.ArticleReference TO project_reviewer;
GRANT SELECT ON dbo.ArticleAssessment TO project_reviewer;
GRANT SELECT ON dbo.EvidenceCandidate TO project_reviewer;
GRANT SELECT, INSERT, UPDATE ON dbo.ReviewDecision TO project_reviewer;
GRANT SELECT ON dbo.CuratedQueueSummary TO project_analyst;
GRANT SELECT ON dbo.CuratedTopicSummary TO project_analyst;
