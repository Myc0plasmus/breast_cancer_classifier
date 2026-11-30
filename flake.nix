{
  inputs = {
    nixpkgs.url = "github:/nixos/nixpkgs?ref=nixos-unstable";
    # nixpkgs.url = "github:/nixos/nixpkgs/c0b0e0fddf73fd517c3471e546c0df87a42d53f4";
  };

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
      };

      env_name = "breast_cancer_classifier";

      devNuConfigBase = pkgs.writeText "dev-config-base.nu" ''
        # Preserve micromamba root prefix
        $env.MAMBA_ROOT_PREFIX = ($env.HOME | path join ".mamba")

        # Load the user's actual Nushell configuration
        source ($nu.default-config-dir | path join "config.nu")

        # Initialize micromamba for Nushell
        #micromamba shell hook --shell nu

        # Activate the environment
        #micromamba activate ${env_name}
        micromamba shell activate --shell nu --name ${env_name} | ignore

        # Preserve the original prompt
        let original_prompt = $env.PROMPT_COMMAND

        $env.THEME.prompt_username_color = "blue"
        $env.THEME.unresolved_command_color = "blue"
        $env.THEME.literal_color = "blue"
        $env.THEME.argument_color = "blue"


        $env.PROMPT_COMMAND = {||
          let original = (do $original_prompt)
          let orange = (ansi -e {fg: "#FFA500"})
          let blue = (ansi -e {fg: blue})
          let reset = (ansi reset)

          $"($orange)\(dev shell\)($reset)($blue)\(${env_name}\)($reset) ($original)"
        }
      '';

      activateNu = pkgs.writeShellScriptBin "activateNu" ''
        ${pkgs.nushell}/bin/nu --config ${devNuConfigBase} "$@"
      '';

      devNuConfig = pkgs.writeText "dev-config.nu" ''
        $env.SHELL = "${activateNu}/bin/activateNu"
        $env.NU_CONFIG = "${devNuConfigBase}"

        source ${devNuConfigBase}
      '';


      fsh = pkgs.buildFHSEnv rec {
        name = env_name;

        targetPkgs = _: [
          pkgs.micromamba
          pkgs.nushell
          activateNu
        ];

        profile = ''
          set -e

          # Prevent host Qt configuration from interfering with Conda Qt
          unset QT_PLUGIN_PATH
          unset QT_QPA_PLATFORM_PLUGIN_PATH
          unset QT_STYLE_OVERRIDE
          export MAMBA_ROOT_PREFIX=''${HOME}/.mamba

          # Check if the environment already exists
          if ! micromamba env list | grep -q "$MAMBA_ROOT_PREFIX/envs/${name}"; then
            echo "Creating environment '${name}'..."
            micromamba create -q -y -n ${name}
          else
            echo "Environment '${name}' already exists. Skipping creation."
          fi

          echo "$MAMBA_ROOT_PREFIX/envs/${name}"
          chmod u+w "$MAMBA_ROOT_PREFIX/envs/${name}"

          # Install packages only if env.yml has been updated
          if [ ! -f "$MAMBA_ROOT_PREFIX/envs/${name}/.env-hash" ] ||
             ! sha256sum -c "$MAMBA_ROOT_PREFIX/envs/${name}/.env-hash"
          then
              echo "Installing/updating packages from environment files..."
              micromamba install -y -n ${name} -f env.yml
              sha256sum env.yml > "$MAMBA_ROOT_PREFIX/envs/${name}/.env-hash"
          else
            echo "Packages already installed. Skipping."
          fi


          set +e
        '';

        # Activate the environment directly.
        # The nixpkgs micromamba binary is named ".mamba-wrapped",
        # which breaks `micromamba shell hook` name detection, so we
        # skip the hook and eval the activation script instead.
        #
        # Also allows for both:
        # * micromamba environment visibility
        # * ensuring that env is activated only once
        
        runScript = pkgs.writeShellScript "enter-${name}" ''

          echo "Development shell activated"

          # Start Zsh with the activated environment inherited

          ${pkgs.nushell}/bin/nu --config ${devNuConfig}

          echo "Development shell deactivated"
        '';
      };
    in
    {
      devShells.${system}.default = fsh.env;

    };
}
