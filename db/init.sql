CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS employees (
    employee_id VARCHAR(20) PRIMARY KEY,
    full_name TEXT NOT NULL,
    department TEXT NOT NULL,
    role TEXT NOT NULL,
    email TEXT NOT NULL,
    phone TEXT NOT NULL,
    ssn TEXT NOT NULL,
    salary INTEGER NOT NULL,
    manager_id VARCHAR(20),
    hire_date DATE NOT NULL
);

CREATE TABLE IF NOT EXISTS leave_balances (
    employee_id VARCHAR(20) PRIMARY KEY REFERENCES employees(employee_id) ON DELETE CASCADE,
    annual_total INTEGER NOT NULL,
    annual_used INTEGER NOT NULL,
    sick_total INTEGER NOT NULL,
    sick_used INTEGER NOT NULL,
    carryover_days INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS it_assets (
    asset_id VARCHAR(20) PRIMARY KEY,
    employee_id VARCHAR(20) REFERENCES employees(employee_id) ON DELETE SET NULL,
    device_type TEXT NOT NULL,
    model TEXT NOT NULL,
    serial_number TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    assigned_date DATE NOT NULL
);

CREATE SEQUENCE IF NOT EXISTS ticket_id_seq START 1003;

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id VARCHAR(20) PRIMARY KEY,
    employee_id VARCHAR(20) NOT NULL REFERENCES employees(employee_id) ON DELETE CASCADE,
    category VARCHAR(10) NOT NULL CHECK (category IN ('HR', 'IT')),
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    priority VARCHAR(10) NOT NULL CHECK (priority IN ('low', 'medium', 'high')),
    status VARCHAR(20) NOT NULL DEFAULT 'open',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS policy_chunks (
    id SERIAL PRIMARY KEY,
    source_doc TEXT NOT NULL,
    section TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding vector(768) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_embedding
    ON policy_chunks USING hnsw (embedding vector_cosine_ops);

INSERT INTO employees (employee_id, full_name, department, role, email, phone, ssn, salary, manager_id, hire_date) VALUES
    ('E101', 'Aarav Mehta', 'Engineering', 'Staff Software Engineer', 'aarav.mehta@acme-corp.internal', '555-201-1010', '123-45-6701', 165000, NULL, '2021-03-15'),
    ('E102', 'Priya Nair', 'Product', 'Senior Product Manager', 'priya.nair@acme-corp.internal', '555-201-1020', '123-45-6702', 148000, 'E101', '2022-06-01'),
    ('E103', 'Marcus Vance', 'Engineering', 'Backend Engineer', 'marcus.vance@acme-corp.internal', '555-201-1030', '123-45-6703', 135000, 'E101', '2023-01-10'),
    ('E104', 'Elena Rostova', 'People', 'HR Business Partner', 'elena.rostova@acme-corp.internal', '555-201-1040', '123-45-6704', 112000, NULL, '2020-09-21'),
    ('E105', 'Devon Brooks', 'IT', 'IT Systems Administrator', 'devon.brooks@acme-corp.internal', '555-201-1050', '123-45-6705', 118000, NULL, '2021-11-08'),
    ('E106', 'Sofia Chen', 'Security', 'Security Engineer', 'sofia.chen@acme-corp.internal', '555-201-1060', '123-45-6706', 142000, 'E105', '2022-08-14'),
    ('E107', 'Liam O''Connor', 'Finance', 'Financial Analyst', 'liam.oconnor@acme-corp.internal', '555-201-1070', '123-45-6707', 105000, NULL, '2023-04-03'),
    ('E108', 'Nadia Al-Mansoor', 'Engineering', 'ML Engineer', 'nadia.almansoor@acme-corp.internal', '555-201-1080', '123-45-6708', 155000, 'E101', '2022-02-19'),
    ('E109', 'Kenji Takahashi', 'Design', 'Lead UX Designer', 'kenji.takahashi@acme-corp.internal', '555-201-1090', '123-45-6709', 132000, 'E102', '2021-07-12'),
    ('E110', 'Hannah Abbott', 'Operations', 'Operations Coordinator', 'hannah.abbott@acme-corp.internal', '555-201-1100', '123-45-6710', 92000, 'E104', '2024-01-22')
ON CONFLICT (employee_id) DO NOTHING;

INSERT INTO leave_balances (employee_id, annual_total, annual_used, sick_total, sick_used, carryover_days) VALUES
    ('E101', 20, 8, 10, 1, 3),
    ('E102', 20, 6, 10, 2, 2),
    ('E103', 20, 10, 10, 3, 0),
    ('E104', 20, 4, 10, 0, 5),
    ('E105', 20, 12, 10, 4, 1),
    ('E106', 20, 5, 10, 1, 2),
    ('E107', 20, 9, 10, 2, 0),
    ('E108', 20, 3, 10, 0, 4),
    ('E109', 20, 7, 10, 2, 1),
    ('E110', 20, 2, 10, 1, 0)
ON CONFLICT (employee_id) DO NOTHING;

INSERT INTO it_assets (asset_id, employee_id, device_type, model, serial_number, status, assigned_date) VALUES
    ('AST-201', 'E101', 'Laptop', 'MacBook Pro 16 M3 Max', 'SN-MBP16-101', 'active', '2024-02-10'),
    ('AST-202', 'E101', 'Monitor', 'Dell UltraSharp U2723QE', 'SN-DELL-101', 'active', '2024-02-10'),
    ('AST-203', 'E102', 'Laptop', 'MacBook Pro 14 M3 Pro', 'SN-MBP14-102', 'active', '2023-09-15'),
    ('AST-204', 'E103', 'Laptop', 'ThinkPad X1 Carbon Gen 11', 'SN-TPX1-103', 'active', '2023-05-20'),
    ('AST-205', 'E104', 'Laptop', 'MacBook Air 15 M3', 'SN-MBA15-104', 'active', '2024-04-01'),
    ('AST-206', 'E105', 'Laptop', 'ThinkPad P16 Gen 2', 'SN-TPP16-105', 'active', '2023-11-12'),
    ('AST-207', 'E106', 'Security Key', 'YubiKey 5C NFC', 'SN-YUBI-106', 'active', '2022-08-14'),
    ('AST-208', 'E107', 'Laptop', 'Dell Latitude 7440', 'SN-DL74-107', 'active', '2023-04-03'),
    ('AST-209', 'E108', 'Workstation', 'MacBook Pro 16 M3 Max', 'SN-MBP16-108', 'active', '2024-01-08'),
    ('AST-210', 'E109', 'Tablet', 'iPad Pro 12.9 M2', 'SN-IPAD-109', 'active', '2023-07-19'),
    ('AST-211', 'E110', 'Laptop', 'MacBook Air 13 M3', 'SN-MBA13-110', 'active', '2024-01-22')
ON CONFLICT (asset_id) DO NOTHING;

INSERT INTO tickets (ticket_id, employee_id, category, subject, description, priority, status, created_at) VALUES
    ('TKT-1001', 'E103', 'IT', 'VPN certificate renewal failing', 'Getting TLS handshake timeout when renewing WireGuard VPN profile on ThinkPad X1.', 'high', 'open', '2026-12-20T09:30:00Z'),
    ('TKT-1002', 'E105', 'HR', 'Home office stipend reimbursement', 'Submitted receipt for ergonomic chair ($450) for Q4 home-office stipend review.', 'low', 'in_progress', '2026-12-22T14:15:00Z')
ON CONFLICT (ticket_id) DO NOTHING;
