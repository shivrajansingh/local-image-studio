import ldm_patched.modules.args_parser as args_parser

args_parser.parser.add_argument(
    "--preset",
    type=str,
    default=None,
    help="Load a preset from presets/<name>.json (for example: default, anime, realistic).",
)

# Engine options are parsed from an explicit argument list only. Library imports
# must never consume the host process' sys.argv, so fall back to parser defaults
# unless a caller (generate_image.py) has already configured them.
if not getattr(args_parser, "configured", False):
    args_parser.args = args_parser.parser.parse_args([])
    args_parser.configured = True

args = args_parser.args
