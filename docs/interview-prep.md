# DisasterLens AI interview preparation

## Study notes

- **API contract.** The client and server agree on names, input types,
  output shapes, and status codes. Open `/docs` and trace an analysis
  from multipart upload through Pydantic validation to its JSON response.
- **Concurrency.** Async handlers can yield while waiting on I/O. PyTorch
  and image processing run in a worker thread with a capacity limit.
  Read the liveness regression test to see how this is verified.
- **Persistence.** A transaction groups the result and all image writes.
  A schema migration records how tables and indexes are created. A cursor
  identifies the last row on the previous page.
- **Model evaluation.** Trace preprocessing, the two masks, calibration,
  and priorities. Explain how an API test with synthetic tensors differs
  from a validation run with real labeled imagery.
- **Operations.** Walk through service startup, migrations, a missing
  checkpoint, and which health route reports each failure.

## Five-minute demo

1. Credit TerraShield AI and identify your changes in Git.
2. Open the dashboard and show how missing models are represented. Describe
   the authorized model provisioning path.
3. With compatible trained checkpoints and authorized imagery, run one real
   analysis, refresh the page, reopen the saved result, and download its PDF.
   If those assets are unavailable, show the deterministic integration
   tests and explain exactly what they verify.
4. Open the migration and point out the transaction and composite index.
5. Explain the capacity limit, the missing-model 503 test, and a measurable
   trigger for moving inference to a durable queue.

## Questions and answers

### HTTP and backend design

1. **What happens when an image pair is submitted?** The server validates
   the multipart fields, reads bounded file chunks, decodes the images,
   runs inference, and stores the result and images in one transaction.
2. **Why use multipart form data?** A single HTTP request can carry binary
   image files and scalar options such as the mask threshold.
3. **Why return 201 with a Location header?** A completed analysis is a
   new resource. Location gives the canonical URL for reading it.
4. **Why can the homepage serve 200 while prediction gives 503?** The
   process can serve pages and saved results when models fail to load.
5. **When do you use 400, 413, and 422?** Application-level image errors
   use 400, oversized uploads use 413, and FastAPI validates field types
   and ranges with 422.
6. **What is dependency injection?** A route asks FastAPI to supply a
   dependency. Tests can supply a controlled substitute for the pipeline.
7. **What is Pydantic’s role?** It parses and validates typed request
   fields and documents response structures used by clients.
8. **Why does an API version matter?** Clients may depend on field and
   status-code behavior. A version supports deliberate compatibility changes.
9. **What does 401 mean here?** The supplied shared API key is missing or
   invalid. It does not represent independent user identity.
10. **Is POST analysis idempotent?** No. Repeating a successful submission
    creates another record. An idempotency key with a unique constraint and
    request fingerprint could support safe retries.

### PostgreSQL and persistence

11. **Why PostgreSQL?** It provides transactions, indexed ordering,
    JSONB, and a local development setup comparable to a hosted database.
12. **What is SQLAlchemy?** It maps Python classes to tables and provides
    a session for executing SQL and tracking writes.
13. **What does Alembic do?** It applies versioned schema changes in a
    known order and records the current revision in the database.
14. **Why use JSONB behind typed API models?** SQL columns support stable
    history queries while JSONB preserves the nested result snapshot.
15. **Why store PNGs as binary?** Base64 expands image data. Binary
    storage keeps the exact bytes without text encoding at rest.
16. **What happens if inserting the last artifact fails?** The transaction
    rolls back the record and earlier artifacts together.
17. **Why use a composite index?** Ordering by creation time and ID
    matches the history query and resolves tied timestamps consistently.
18. **How does cursor pagination work?** The server looks up the cursor
    row and selects records with earlier ordering keys.
19. **What is a foreign key?** It requires an artifact to reference an
    existing analysis. Cascade deletes remove its dependents together.
20. **Why avoid wrapping inference in a database transaction?** Inference
    can be slow. Holding connections and locks during compute increases contention.
21. **What does a database connection pool do?** It reuses connections so
    each request avoids a full network handshake.
22. **What would justify object storage?** Growing artifact volume,
    backup cost, or latency from transferring large images through the database.
23. **How could you implement deletion safely?** Authorize the operator,
    delete the analysis and its artifacts transactionally, and handle backup
    retention separately.

### Concurrency, testing, and debugging

24. **Why can an async route block?** A synchronous CPU-heavy call occupies
    the event loop until it returns, delaying other coroutines.
25. **What does the inference capacity limiter do?** It bounds active
    inference to one call per process. Other calls wait for a slot.
26. **When would you add a queue?** When measured runtime exceeds request
    budgets or jobs need durable retries, progress updates, or crash recovery.
27. **What is a fixture?** It provides reusable test setup, such as a
    configured client, PNG bytes, or a migrated temporary database.
28. **Why remove the global skip hook?** It hid code failures in tests that
    had no dependency on models or imagery.
29. **What does a deterministic pipeline test verify?** It verifies the
    application contract and storage around known arrays. It cannot establish
    accuracy on satellite imagery.
30. **What does a smoke test verify?** It checks that the main application
    surface starts or responds and quickly catches major breakage.
31. **How is non-blocking behavior tested?** A prediction waits in a worker
    while the same event loop responds to a liveness request.
32. **Why test PostgreSQL as well as SQLite?** The databases differ in
    typing, time zones, SQL features, and migration behavior.
33. **Why test readiness separately from startup?** Dependencies can fail
    while the process remains alive, or recover independently later.

### Frontend, security, and deployment

34. **What state does the browser keep?** It holds selected files, readiness,
    pagination state, the current result and its saved analysis ID.
35. **How does a page refresh recover a result?** The browser fetches history
    summaries and requests the selected stored analysis by ID.
36. **Why render persisted values with textContent?** It treats values as
    literal text so they cannot become markup.
37. **How does the dashboard handle an expired or incorrect shared key?**
    It interprets 401, prompts for a key, and retries only after the operator
    supplies it.
38. **Why separate liveness from readiness?** Liveness is about the process.
    Readiness is about dependencies being available for the intended workload.
39. **Why run the container as non-root?** It reduces the privileges of
    the app process inside the container and limits accidental writes.
40. **What does a Compose named volume do?** It keeps database files outside
    the service container so recreating the container preserves them.
41. **Why run migration as a separate service?** One operator-controlled
    schema step can finish before application instances accept traffic.
42. **What must change for a multi-user product?** Add user identity, scope
    every result and artifact by owner, and use shared rate controls and
    operational policies.
43. **Why enforce both file and pixel limits?** A compressed file can be
    small on disk and still require substantial memory when decoded.
44. **What is a CI job?** A workflow step on a clean runner that checks
    changes consistently, such as running tests against PostgreSQL or
    building and starting the Compose stack.

### ML integration and model limitations

45. **What does Stage 1 do?** It predicts a probability of building
    footprint for each pixel in the pre-disaster image.
46. **What does Stage 2 do?** A shared encoder processes both images and a
    decoder labels pixels by building damage class.
47. **Why use nearest-neighbor resizing on masks?** It copies category
    values and preserves their integer identities.
48. **What does confidence calibration change?** A positive temperature
    rescales logits, changing probabilities while preserving class order.
49. **Why store checkpoint hashes?** They identify the bytes used for an
    analysis and help prevent calibration from being reused with another model.
50. **How do you avoid scene leakage?** Put all tiles from a source scene
    in the same partition. Adjacent imagery can otherwise inflate validation results.
51. **Why does weights-only checkpoint loading matter?** It restricts
    deserialization to supported tensor-oriented structures. Provenance and
    verified hashes are still needed to trust the artifact source.
52. **Which metrics explain class imbalance?** Per-class precision, recall,
    F1 and confusion counts reveal weak classes. A single accuracy can hide them.
53. **Why can estimated building counts be wrong?** Touching roofs may
    become one connected component. Mask disagreement can also split a building.
54. **What should an interviewer see before you claim a model improvement?**
    A reproducible comparison on the same documented data split with exact
    artifacts, configuration, per-class metrics and limitations.
