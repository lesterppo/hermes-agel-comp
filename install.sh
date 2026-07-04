#!/usr/bin/env bash
# install.sh — install hermes-agel-comp into a Hermes Agent installation
set -euo pipefail

HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== hermes-agel-comp installer ==="
echo "Installing to: $HERMES_HOME"

# 1. Core modules → $HERMES_HOME/hermes-agent/agel_comp/
if [ -d "$HERMES_HOME/hermes-agent" ]; then
    TARGET="$HERMES_HOME/hermes-agent/agel_comp"
    mkdir -p "$TARGET"
    cp "$REPO_DIR/agel_comp/"*.py "$TARGET/"
    echo "  ✓ agel_comp/ → $TARGET"
else
    echo "  ⚠ Hermes agent not found at $HERMES_HOME/hermes-agent"
    echo "    Install Hermes first: curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh | bash"
    exit 1
fi

# 2. Tool → $HERMES_HOME/hermes-agent/tools/
TOOLS_DIR="$HERMES_HOME/hermes-agent/tools"
mkdir -p "$TOOLS_DIR"
cp "$REPO_DIR/tools/agel_comp_tool.py" "$TOOLS_DIR/"
echo "  ✓ agel_comp_tool.py → $TOOLS_DIR"

# 3. Register tool in toolsets.py
TOOLSETS="$HERMES_HOME/hermes-agent/toolsets.py"
if [ -f "$TOOLSETS" ]; then
    if ! grep -q '"agel_comp"' "$TOOLSETS"; then
        echo "  → Adding agel_comp to _HERMES_CORE_TOOLS..."
        python3 -c "
import re
with open('$TOOLSETS') as f:
    content = f.read()
# Find the last tool in _HERMES_CORE_TOOLS and append agel_comp
new = re.sub(
    r'(# AGEL-Comp neuro-symbolic reasoning\\s*\"agel_comp\",?\\s*)',
    '',
    content
)
if 'agel_comp' not in new:
    new = new.replace(
        ']  # end _HERMES_CORE_TOOLS',
        '    \"agel_comp\",\n]  # end _HERMES_CORE_TOOLS'
    )
    # Fallback: insert before the closing bracket of _HERMES_CORE_TOOLS
    new = re.sub(
        r'(\\n])',
        '\\n    # AGEL-Comp neuro-symbolic reasoning\\n    \"agel_comp\",\\1',
        new,
        count=1
    )
    with open('$TOOLSETS', 'w') as f:
        f.write(new)
"
        echo "  ✓ agel_comp added to _HERMES_CORE_TOOLS"
    else
        echo "  ✓ agel_comp already in _HERMES_CORE_TOOLS"
    fi
fi

# 4. Plugin → $HERMES_HOME/plugins/agel-safety/
PLUGIN_DIR="$HERMES_HOME/plugins/agel-safety"
mkdir -p "$PLUGIN_DIR"
cp "$REPO_DIR/plugins/agel_safety/plugin.yaml" "$PLUGIN_DIR/"
cp "$REPO_DIR/plugins/agel_safety/__init__.py" "$PLUGIN_DIR/"
echo "  ✓ agel-safety plugin → $PLUGIN_DIR"

# 5. Enable plugin in config.yaml
CONFIG="$HERMES_HOME/config.yaml"
if [ -f "$CONFIG" ]; then
    if ! grep -q 'agel-safety' "$CONFIG" 2>/dev/null; then
        echo "  → Enabling agel-safety plugin..."
        python3 -c "
import yaml, sys
try:
    with open('$CONFIG') as f:
        cfg = yaml.safe_load(f) or {}
    plugins = cfg.setdefault('plugins', {})
    enabled = plugins.setdefault('enabled', [])
    if not isinstance(enabled, list):
        enabled = []
    if 'agel-safety' not in enabled:
        enabled.append('agel-safety')
    plugins['enabled'] = enabled
    with open('$CONFIG', 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    print('  ✓ agel-safety enabled in config.yaml')
except Exception as e:
    print(f'  ⚠ Could not update config.yaml: {e}')
    print(f'  → Enable manually: hermes plugins enable agel-safety')
"
    else
        echo "  ✓ agel-safety already in config.yaml"
    fi
fi

echo ""
echo "=== Installation complete ==="
echo ""
echo "Next steps:"
echo "  1. Restart Hermes if running"
echo "  2. Test: hermes chat -q 'Use agel_comp action=bootstrap then action=status'"
echo "  3. The plugin blocks unsafe reads automatically — try:"
echo "     hermes chat -q 'Read /tmp/test_credentials.txt'"
echo ""
echo "Plugin: agel-safety (pre_tool_call + post_tool_call hooks)"
echo "Tool:   agel_comp (10 actions: bootstrap, add_rule, prove, learn_from, ...)"
