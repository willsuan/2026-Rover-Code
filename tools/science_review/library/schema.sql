-- Each source has exactly one measurement domain and one ordered grid.
PRAGMA foreign_keys = ON;
PRAGMA user_version = 1;

CREATE TABLE sources (
    domain TEXT PRIMARY KEY NOT NULL,
    unit TEXT NOT NULL,
    axis_unit TEXT NOT NULL CHECK (axis_unit = 'nm'),
    instrument TEXT NOT NULL,
    citation TEXT NOT NULL,
    url TEXT NOT NULL,
    license TEXT NOT NULL,
    license_url TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    selection_sha256 TEXT NOT NULL,
    provenance TEXT NOT NULL,
    CHECK ((domain = 'reflectance' AND unit = 'fraction')
        OR (domain = 'absorbance' AND unit = 'OD'))
);

CREATE TABLE axis (
    domain TEXT REFERENCES sources,
    channel INTEGER CHECK (channel >= 0),
    wavelength_nm REAL NOT NULL CHECK (wavelength_nm > 0),
    PRIMARY KEY (domain, channel),
    UNIQUE (domain, wavelength_nm)
) WITHOUT ROWID;

CREATE TABLE samples (
    id TEXT PRIMARY KEY NOT NULL,
    domain TEXT NOT NULL REFERENCES sources,
    sample_name TEXT NOT NULL,
    group_id TEXT NOT NULL,
    label TEXT NOT NULL,
    role TEXT NOT NULL,
    fold INTEGER,
    components INTEGER,
    UNIQUE (id, domain),
    UNIQUE (domain, sample_name),
    CHECK (
        (domain = 'reflectance' AND role IN ('known', 'outside')
          AND fold IS NOT NULL AND fold BETWEEN 1 AND 5 AND components IS NULL)
        OR
        (domain = 'absorbance' AND fold IS NULL AND components IS NOT NULL
          AND ((components IN (1, 2) AND role = 'development')
            OR (components IN (3, 4) AND role = 'challenge')))
    )
);
CREATE INDEX samples_by_role ON samples(domain, role, fold);

-- Concentration labels remain separate from the optical observations.
CREATE TABLE concentrations (
    sample_id TEXT PRIMARY KEY NOT NULL,
    domain TEXT NOT NULL DEFAULT 'absorbance' CHECK (domain = 'absorbance'),
    cu_mol_l REAL NOT NULL CHECK (cu_mol_l >= 0),
    co_mol_l REAL NOT NULL CHECK (co_mol_l >= 0),
    cr_mol_l REAL NOT NULL CHECK (cr_mol_l >= 0),
    ni_mol_l REAL NOT NULL CHECK (ni_mol_l >= 0),
    FOREIGN KEY (sample_id, domain) REFERENCES samples(id, domain)
);

CREATE TABLE readings (
    sample_id TEXT,
    domain TEXT NOT NULL,
    channel INTEGER,
    value REAL NOT NULL,
    PRIMARY KEY (sample_id, channel),
    FOREIGN KEY (sample_id, domain) REFERENCES samples(id, domain),
    FOREIGN KEY (domain, channel) REFERENCES axis(domain, channel)
) WITHOUT ROWID;

CREATE VIEW points AS
    SELECT sample_id, domain, channel, wavelength_nm, value, unit
    FROM readings JOIN axis USING (domain, channel) JOIN sources USING (domain);

-- Keep the query's labels and concentrations out of candidate retrieval.
-- The comparison must use a query ID. There is no global mineral training set.
CREATE VIEW eligible_pairs AS
    SELECT q.id AS query_id, r.id AS reference_id, r.domain
    FROM samples q JOIN samples r ON q.domain = r.domain AND q.group_id <> r.group_id
    WHERE (r.role = 'known' AND r.fold <> q.fold) OR r.role = 'development';
