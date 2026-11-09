rule resolve_config:
    input:
        config="config/config.yaml",
        schema="workflow/schemas/config.schema.yaml"
    output:
        RESOLVED
    params:
        resolved=json.dumps(config, sort_keys=True)
    log:
        "logs/tcga/resolve_config.log"
    script:
        "../scripts/resolve_config.py"
