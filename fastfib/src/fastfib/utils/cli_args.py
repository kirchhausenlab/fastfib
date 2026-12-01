import argparse

from fastfib.utils.config import _default_config_path


def _parse_cli_overrides(
    parser: argparse.ArgumentParser,
    unknown_args: list[str],
) -> list[str]:
    overrides: list[str] = []
    i = 0
    while i < len(unknown_args):
        token = unknown_args[i]
        if token.startswith("--"):
            key_value = token[2:]
            if key_value == "":
                parser.error("Malformed override '--'. Expected --key value or --key=value.")
            if "=" in key_value:
                key, value = key_value.split("=", 1)
                if key == "":
                    parser.error(f"Malformed override '{token}'. Expected non-empty key before '='.")
                overrides.append(f"{key}={value}")
                i += 1
                continue

            if i + 1 >= len(unknown_args):
                parser.error(f"Missing value for override '{token}'. Use --key value or --key=value.")
            value = unknown_args[i + 1]
            if value.startswith("--"):
                parser.error(f"Missing value for override '{token}'. Got '{value}' instead.")
            overrides.append(f"{key_value}={value}")
            i += 2
            continue

        if "=" in token and not token.startswith("-"):
            key, _value = token.split("=", 1)
            if key == "":
                parser.error(f"Malformed override '{token}'. Expected non-empty key before '='.")
            overrides.append(token)
            i += 1
            continue

        parser.error(
            f"Unrecognized argument '{token}'. Use --key value, --key=value, or key=value for config overrides."
        )
    return overrides


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=_default_config_path())
    args, unknown_args = parser.parse_known_args(argv)
    args.overrides = _parse_cli_overrides(parser, unknown_args)
    return args
