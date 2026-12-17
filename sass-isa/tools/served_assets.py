"""The schema files the viewer can serve for an architecture."""
from collections import namedtuple

Asset = namedtuple("Asset", "name scope required served gz binds producer pinned")


ROWS = (
    Asset(name='MANIFEST.json', scope='arch', required=False, served=False, gz=False, binds=(), producer=None, pinned=False),
    Asset(name='schema.json', scope='arch', required=True, served=True, gz=False, binds=(), producer=None, pinned=True),
    Asset(name='corpus_attest.json', scope='arch', required=True, served=True, gz=False, binds=(('_meta.schema_sha256', 'schema'), ('_meta.cache_sha256', 'corpus')), producer=None, pinned=True),
    Asset(name='modifier_names.json', scope='arch', required=True, served=True, gz=False, binds=(('_meta.arch', 'arch'), ('_meta.schema_sha256', 'schema'), ('_meta.attestation_sha256', 'corpus_attest.json')), producer=None, pinned=True),
    Asset(name='unverified.json', scope='arch', required=True, served=True, gz=False, binds=(('_meta.arch', 'arch'), ('_meta.schema_sha256', 'schema'), ('_meta.attestation_sha256', 'corpus_attest.json')), producer=None, pinned=True),
    Asset(name='descriptions.json', scope='arch', required=True, served=True, gz=False, binds=(), producer=None, pinned=True),
    Asset(name='coverage_absent.json', scope='arch', required=True, served=True, gz=False, binds=(('_meta.schema_sha256', 'schema'),), producer=None, pinned=True),
    Asset(name='factored_groups.json.gz', scope='arch', required=True, served=True, gz=False, binds=(('_meta.arch', 'arch'), ('_meta.schema_sha256', 'schema')), producer=None, pinned=True),
    Asset(name='rw_synth.json.gz', scope='arch', required=True, served=True, gz=False, binds=(('_meta.arch', 'arch'), ('_meta.schema_sha256', 'schema')), producer=None, pinned=True),
    Asset(name='rw_annotations.json', scope='arch', required=True, served=True, gz=False, binds=(('_meta.arch', 'arch'), ('_meta.schema_sha256', 'schema'), ('_meta.corpus_sha256', 'corpus'), ('_meta.synth_sha256', 'rw_synth.json.gz')), producer=None, pinned=True),
    Asset(name='silicon_legality.json', scope='arch', required=False, served=True, gz=False, binds=(('_meta.arch', 'arch'), ('_meta.schema_sha', 'schema'), ('verdicts', 'nonempty')), producer=None, pinned=True),
    Asset(name='reserved_overrides.json', scope='arch', required=False, served=True, gz=False, binds=(('_meta.arch', 'arch'), ('_meta.target_schema.sha256', 'schema')), producer=None, pinned=True),
    Asset(name='witnesses.json', scope='arch', required=True, served='witness', gz=False, binds=(('_meta.arch', 'arch'), ('_meta.schema_sha256', 'schema')), producer=None, pinned=True),
    Asset(name='pipes.json', scope='arch', required=True, served=True, gz=False, binds=(('_meta.arch', 'arch'),), producer=None, pinned=True),
    Asset(name='variant_pipes.json', scope='arch', required=False, served=True, gz=False, binds=(), producer=None, pinned=True),
    Asset(name='samples.json', scope='arch', required=False, served=True, gz=False, binds=(('_meta.arch', 'arch'), ('_meta.schema_sha256', 'schema')), producer=None, pinned=True),
    Asset(name='ptx_correlation.json.gz', scope='arch', required=True, served=True, gz=False, binds=(), producer=None, pinned=True),
    Asset(name='tileir_correlation.json.gz', scope='arch', required=False, served=True, gz=False, binds=(), producer=None, pinned=True),
)


def rows(scope: str) -> tuple:
    return tuple(a for a in ROWS if a.scope == scope)


def stored(a: Asset) -> str:
    """The name the tree stores a row under."""
    return a.name + ".gz" if a.gz else a.name


if __name__ == "__main__":  # For shell consumers: <scope> <stored> <served name> [witness]
    for a in (a for a in ROWS if a.served):
        print("\t".join((a.scope, stored(a), a.name) + (("witness",) if a.served == "witness" else ())))
