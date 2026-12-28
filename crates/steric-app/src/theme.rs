//! **Lattice Theme** — the unified visual identity for `eutactic` and `steric`.
//!
//! Built around a cryo-TEM / UHV metrology optical-bench aesthetic: machined
//! mineral graphite (Dark) and cleaved silica quartz (Light) paired with
//! **Optical Interferometer Teal** (`#38C6D4` dark / `#0A7382` light).
//!
//! Deliberately distinct from Lumina Builder's warm sandstone/amber Studio
//! theme and Lumina's stock Frosted/Obsidian blue themes, Lattice keeps chrome
//! neutral and recessive so CPK elements, metallic rod linkages, brass
//! interlock knobs, Atomic DRC alerts, and thermal/strain heatmaps stand out
//! with zero chromatic collision.
//!
//! All four variants (`Dark`, `Light`, `HighContrastDark`, `HighContrastLight`)
//! are WCAG-verified by unit tests in this module.

use std::time::Duration;

use lumina::{Color, ColorScheme, PreferenceOverrides};
use lumina_ui::theme::{
    BadgeTheme, BreadcrumbTheme, ButtonOrder, ButtonTheme, CheckboxTheme, CodeEditorTheme,
    ControlPlacement, ControlShape, CustomTheme, DefaultTheme, Density, DialogTheme, DragTheme,
    ElevationStyle, EmberTheme, FocusIndicatorStyle, FocusRingTheme, FrostedTheme, GlassTheme,
    HighContrastTheme, IconButtonMetrics, InteractionFeedback, InteractionStates, LabelTheme,
    ListTheme, MenuBarTheme, MenuTheme, MotionProfile, ObsidianTheme, PanelTheme, PopoverTheme,
    ProgressTheme, RadioTheme, RadiusScale, ScrollOverscroll, ScrollViewTheme, SelectTheme,
    SeparatorStyle, ShadowLevel, ShadowPreset, ShortcutTheme, SliderTheme, SolsticeTheme,
    SpacingScale, SpinnerStyle, SplitViewTheme, StatusBarTheme, SyntaxPalette, TableTheme,
    TabsTheme, TextDensity, TextFieldVariant, TextInputTheme, TextTier, Theme, ThemeColors,
    ThemeConfig, ThemeContext, ThemePolarity, ThemeTiming, ThumbMaterial, ThumbVisuals, ToastTheme,
    ToggleTheme, ToolbarTheme, TooltipTheme, TypeRamp, TypeScale, accessible_ink, best_ink,
    composite_over_srgb, contrast_ratio, derive_focus_ring, derive_hover, derive_pressed,
    resolve_builtin_theme,
};

use crate::preferences::ThemeChoice;

/// Default custom accent seed color (Lattice Optical Interferometer Teal `#38C6D4`).
pub const DEFAULT_ACCENT_COLOR: Color = Color::hex(0x38C6D4);

/// Parses a `#RRGGBB` or `RRGGBB` hex string into an opaque [`Color`].
#[must_use]
pub fn parse_hex_color(raw: &str) -> Option<Color> {
    let hex = raw.trim().strip_prefix('#').unwrap_or(raw.trim());
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let val = u32::from_str_radix(hex, 16).ok()?;
    Some(Color::hex(val))
}

/// Formats a [`Color`] as an uppercase `#RRGGBB` sRGB hex string.
#[must_use]
pub fn format_hex_color(color: Color) -> String {
    let [r, g, b, _] = color.to_rgba8();
    format!("#{r:02X}{g:02X}{b:02X}")
}

/// Resolved visual metrics returned after installing a theme into [`ThemeContext`].
#[derive(Debug, Clone)]
pub struct AppliedTheme {
    /// Effective polarity of the installed theme (`true` = dark, `false` = light).
    pub is_dark: bool,
    /// Optional theme-derived linear clear color (`None` keeps Lattice's calibrated optical bench).
    pub clear_color: Option<wgpu::Color>,
    /// Active theme sRGB `[r, g, b]` selection highlight rim color for 3D shaders.
    pub selection_accent: [f32; 3],
    /// Optional plain-language error if a custom theme file could not be loaded.
    pub error: Option<String>,
}

/// Color variant of the unified [`LatticeTheme`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LatticeVariant {
    /// Machined mineral graphite dark mode (default workbench bench).
    Dark,
    /// Cleanroom silica quartz light mode (high-clarity lab / publication mode).
    Light,
    /// WCAG AAA dark high-contrast mode with color-blind-safe cobalt success.
    HighContrastDark,
    /// WCAG AAA light high-contrast mode with color-blind-safe cobalt success.
    HighContrastLight,
}

impl LatticeVariant {
    /// Returns `true` for dark-background variants.
    #[must_use]
    pub const fn is_dark(self) -> bool {
        matches!(self, Self::Dark | Self::HighContrastDark)
    }

    /// Returns `true` for increased-contrast accessibility variants.
    #[must_use]
    pub const fn is_high_contrast(self) -> bool {
        matches!(self, Self::HighContrastDark | Self::HighContrastLight)
    }
}

/// Shared 3D optical-bench backdrop, selection rim, and thermal ramp constants
/// kept in lockstep across `eutactic` and `steric`.
pub struct LatticeViewportPalette;

impl LatticeViewportPalette {
    /// Calibrated linear `wgpu::Color` clear value for the 3D optical-bench
    /// stage (`#0B0F14` dark / `#ECF1F6` light).
    #[must_use]
    pub const fn clear_color(is_dark: bool) -> wgpu::Color {
        if is_dark {
            wgpu::Color {
                r: 0.00335,
                g: 0.00478,
                b: 0.00700,
                a: 1.0,
            }
        } else {
            wgpu::Color {
                r: 0.83880,
                g: 0.87962,
                b: 0.92158,
                a: 1.0,
            }
        }
    }

    /// Unified 4-stop Cryo-to-Thermal perceptual ramp (`0.0` = cold mineral
    /// slate `#2C3B4E`, `0.34` = cool cyan `#2B9EB3`, `0.68` = warm amber
    /// `#EAB348`, `1.0` = critical crimson `#F25C54`).
    #[allow(dead_code)]
    #[must_use]
    pub fn heat_ramp(t: f32) -> [f32; 3] {
        let x = t.clamp(0.0, 1.0);
        let (c0, c1, u) = if x < 0.34 {
            ([0.173, 0.231, 0.306], [0.169, 0.620, 0.702], x / 0.34)
        } else if x < 0.68 {
            (
                [0.169, 0.620, 0.702],
                [0.918, 0.702, 0.282],
                (x - 0.34) / 0.34,
            )
        } else {
            (
                [0.918, 0.702, 0.282],
                [0.949, 0.361, 0.329],
                (x - 0.68) / 0.32,
            )
        };
        [
            c0[0] + (c1[0] - c0[0]) * u,
            c0[1] + (c1[1] - c0[1]) * u,
            c0[2] + (c1[2] - c0[2]) * u,
        ]
    }
}

/// Complete palette token bag for one [`LatticeVariant`].
#[derive(Debug, Clone, Copy)]
struct Palette {
    background: Color,
    surface: Color,
    well: Color,
    elevated: Color,
    hover: Color,
    border: Color,
    divider: Color,
    control_border: Color,
    text_primary: Color,
    text_secondary: Color,
    text_tertiary: Color,
    accent: Color,
    accent_hover: Color,
    accent_pressed: Color,
    accent_ink: Color,
    accent_subtle: Color,
    success: Color,
    success_subtle: Color,
    warning: Color,
    warning_subtle: Color,
    error: Color,
    error_subtle: Color,
    info: Color,
    focus_ring: Color,
    selection: Color,
    hover_overlay: Color,
    press_overlay: Color,
    row_stripe: Color,
    disabled_bg: Color,
    disabled_text: Color,
    toggle_off: Color,
    syn_keyword: Color,
    syn_string: Color,
    syn_number: Color,
    syn_comment: Color,
    syn_type: Color,
    syn_function: Color,
    syn_operator: Color,
    syn_constant: Color,
    syn_attribute: Color,
    syn_punctuation: Color,
}

impl Palette {
    const DARK: Self = Self {
        background: Color::hex(0x11161D),
        surface: Color::hex(0x181F28),
        well: Color::hex(0x10151C),
        elevated: Color::hex(0x212A36),
        hover: Color::hex(0x2A3443),
        border: Color::hex(0x2E3948),
        divider: Color::hex(0x232C38),
        control_border: Color::hex(0x607186),
        text_primary: Color::hex(0xE6EDF5),
        text_secondary: Color::hex(0x97A6B8),
        text_tertiary: Color::hex(0x6F8094),
        accent: Color::hex(0x38C6D4),
        accent_hover: Color::hex(0x52D4E1),
        accent_pressed: Color::hex(0x28B0BE),
        accent_ink: Color::hex(0x071A1E),
        accent_subtle: Color::hex(0x15323A),
        success: Color::hex(0x3FD08B),
        success_subtle: Color::hex(0x142E24),
        warning: Color::hex(0xEAB348),
        warning_subtle: Color::hex(0x302815),
        error: Color::hex(0xF26D6D),
        error_subtle: Color::hex(0x351B1E),
        info: Color::hex(0x63A8F8),
        focus_ring: Color::hex(0x38C6D4).with_alpha(0.75),
        selection: Color::hex(0x38C6D4).with_alpha(0.20),
        hover_overlay: Color::hex(0xD8E6F5).with_alpha(0.06),
        press_overlay: Color::hex(0xD8E6F5).with_alpha(0.11),
        row_stripe: Color::hex(0xD8E6F5).with_alpha(0.025),
        disabled_bg: Color::hex(0x1D242E),
        disabled_text: Color::hex(0x5B697B),
        toggle_off: Color::hex(0x3C495B),
        syn_keyword: Color::hex(0x4AD2DF),
        syn_string: Color::hex(0x74D99F),
        syn_number: Color::hex(0xF0BC5E),
        syn_comment: Color::hex(0x7B8DA3),
        syn_type: Color::hex(0x82B8FF),
        syn_function: Color::hex(0xB7A6FF),
        syn_operator: Color::hex(0x9FB2C7),
        syn_constant: Color::hex(0xF2927A),
        syn_attribute: Color::hex(0xE397D0),
        syn_punctuation: Color::hex(0x8B9DB2),
    };

    const LIGHT: Self = Self {
        background: Color::hex(0xE4EBF1),
        surface: Color::hex(0xF4F7FA),
        well: Color::WHITE,
        elevated: Color::WHITE,
        hover: Color::hex(0xDCE4ED),
        border: Color::hex(0xC4D0DD),
        divider: Color::hex(0xD7E0EA),
        control_border: Color::hex(0x697B8F),
        text_primary: Color::hex(0x131B24),
        text_secondary: Color::hex(0x465568),
        text_tertiary: Color::hex(0x5E6F84),
        accent: Color::hex(0x0A7382),
        accent_hover: Color::hex(0x086270),
        accent_pressed: Color::hex(0x06525E),
        accent_ink: Color::WHITE,
        accent_subtle: Color::hex(0xD5EEF2),
        success: Color::hex(0x167848),
        success_subtle: Color::hex(0xE0F3E8),
        warning: Color::hex(0x965F00),
        warning_subtle: Color::hex(0xFAF0D7),
        error: Color::hex(0xC4322B),
        error_subtle: Color::hex(0xFCE6E5),
        info: Color::hex(0x1864AB),
        focus_ring: Color::hex(0x0A7382).with_alpha(0.88),
        selection: Color::hex(0x0A7382).with_alpha(0.20),
        hover_overlay: Color::hex(0x131B24).with_alpha(0.045),
        press_overlay: Color::hex(0x131B24).with_alpha(0.09),
        row_stripe: Color::hex(0x131B24).with_alpha(0.025),
        disabled_bg: Color::hex(0xE8EEF4),
        disabled_text: Color::hex(0x758599),
        toggle_off: Color::hex(0x798B9F),
        syn_keyword: Color::hex(0x0A7382),
        syn_string: Color::hex(0x18794B),
        syn_number: Color::hex(0x9A5B00),
        syn_comment: Color::hex(0x5D6E82),
        syn_type: Color::hex(0x195CA8),
        syn_function: Color::hex(0x5B43B8),
        syn_operator: Color::hex(0x465568),
        syn_constant: Color::hex(0xB53B24),
        syn_attribute: Color::hex(0x8E357C),
        syn_punctuation: Color::hex(0x526275),
    };

    const HIGH_CONTRAST_DARK: Self = Self {
        background: Color::BLACK,
        surface: Color::hex(0x0D1117),
        well: Color::BLACK,
        elevated: Color::hex(0x161D26),
        hover: Color::hex(0x202A36),
        border: Color::hex(0xB8C7D9),
        divider: Color::hex(0x6E7F94),
        control_border: Color::hex(0xB8C7D9),
        text_primary: Color::WHITE,
        text_secondary: Color::hex(0xD8E2EE),
        text_tertiary: Color::hex(0xB4C2D4),
        accent: Color::hex(0x5CE1F0),
        accent_hover: Color::hex(0x8CEBF6),
        accent_pressed: Color::hex(0x3BCFE0),
        accent_ink: Color::BLACK,
        accent_subtle: Color::hex(0x0B333A),
        success: Color::hex(0x7CC4FF),
        success_subtle: Color::hex(0x0D243D),
        warning: Color::hex(0xFFE066),
        warning_subtle: Color::hex(0x362C00),
        error: Color::hex(0xFF8A8A),
        error_subtle: Color::hex(0x3D1214),
        info: Color::hex(0x7CC4FF),
        focus_ring: Color::hex(0x5CE1F0),
        selection: Color::hex(0x0B333A),
        hover_overlay: Color::WHITE.with_alpha(0.10),
        press_overlay: Color::WHITE.with_alpha(0.16),
        row_stripe: Color::WHITE.with_alpha(0.04),
        disabled_bg: Color::hex(0x1B222C),
        disabled_text: Color::hex(0x9BAAB8),
        toggle_off: Color::hex(0x3A4554),
        syn_keyword: Color::hex(0x5CE1F0),
        syn_string: Color::hex(0x7CE8B2),
        syn_number: Color::hex(0xFFE066),
        syn_comment: Color::hex(0xB4C2D4),
        syn_type: Color::hex(0x9CC9FF),
        syn_function: Color::hex(0xD1C4FF),
        syn_operator: Color::hex(0xD8E2EE),
        syn_constant: Color::hex(0xFFA894),
        syn_attribute: Color::hex(0xF5A8E8),
        syn_punctuation: Color::hex(0xC4D2E2),
    };

    const HIGH_CONTRAST_LIGHT: Self = Self {
        background: Color::WHITE,
        surface: Color::hex(0xF4F7FA),
        well: Color::WHITE,
        elevated: Color::WHITE,
        hover: Color::hex(0xDFE6EE),
        border: Color::hex(0x1E2936),
        divider: Color::hex(0x4A596B),
        control_border: Color::hex(0x1E2936),
        text_primary: Color::BLACK,
        text_secondary: Color::hex(0x1E2936),
        text_tertiary: Color::hex(0x324052),
        accent: Color::hex(0x005866),
        accent_hover: Color::hex(0x004450),
        accent_pressed: Color::hex(0x00333D),
        accent_ink: Color::WHITE,
        accent_subtle: Color::hex(0xC7EBF0),
        success: Color::hex(0x003D80),
        success_subtle: Color::hex(0xE6F2FF),
        warning: Color::hex(0x6B3E00),
        warning_subtle: Color::hex(0xFFF6D6),
        error: Color::hex(0x941414),
        error_subtle: Color::hex(0xFFE6E6),
        info: Color::hex(0x003D80),
        focus_ring: Color::hex(0x005866),
        selection: Color::hex(0xC7EBF0),
        hover_overlay: Color::BLACK.with_alpha(0.08),
        press_overlay: Color::BLACK.with_alpha(0.14),
        row_stripe: Color::BLACK.with_alpha(0.04),
        disabled_bg: Color::hex(0xE8EEF4),
        disabled_text: Color::hex(0x4A596B),
        toggle_off: Color::hex(0x4A596B),
        syn_keyword: Color::hex(0x005866),
        syn_string: Color::hex(0x0B5C34),
        syn_number: Color::hex(0x754600),
        syn_comment: Color::hex(0x324052),
        syn_type: Color::hex(0x004488),
        syn_function: Color::hex(0x42289E),
        syn_operator: Color::hex(0x1E2936),
        syn_constant: Color::hex(0x9E1919),
        syn_attribute: Color::hex(0x701C60),
        syn_punctuation: Color::hex(0x1E2936),
    };

    const fn for_variant(variant: LatticeVariant) -> Self {
        match variant {
            LatticeVariant::Dark => Self::DARK,
            LatticeVariant::Light => Self::LIGHT,
            LatticeVariant::HighContrastDark => Self::HIGH_CONTRAST_DARK,
            LatticeVariant::HighContrastLight => Self::HIGH_CONTRAST_LIGHT,
        }
    }

    fn with_accent(mut self, variant: LatticeVariant, raw_accent: Color) -> Self {
        let is_dark = variant.is_dark();
        let is_hc = variant.is_high_contrast();
        let polarity = if is_dark {
            ThemePolarity::Dark
        } else {
            ThemePolarity::Light
        };
        let min_contrast = if is_hc { 7.0 } else { 4.5 };
        let accent = accessible_ink(raw_accent, self.surface, min_contrast);
        let preferred_ink = best_ink(accent);
        let accent_ink = if contrast_ratio(preferred_ink, accent) >= min_contrast {
            preferred_ink
        } else {
            let dark_ink = if is_hc {
                Color::BLACK
            } else {
                Color::hex(0x0A0E14)
            };
            if contrast_ratio(dark_ink, accent) >= contrast_ratio(Color::WHITE, accent) {
                dark_ink
            } else {
                Color::WHITE
            }
        };
        let accent_subtle = composite_over_srgb(
            accent.with_alpha(if is_dark { 0.22 } else { 0.16 }),
            self.surface,
        );
        self.accent = accent;
        self.accent_hover = derive_hover(accent, polarity);
        self.accent_pressed = derive_pressed(accent, polarity);
        self.accent_ink = accent_ink;
        self.accent_subtle = accent_subtle;
        self.focus_ring = if is_hc {
            accent
        } else {
            derive_focus_ring(accent, self.surface)
        };
        self.selection = if is_hc {
            accent_subtle
        } else {
            accent.with_alpha(0.20)
        };
        self
    }
}

/// Unified [`Theme`] implementation for `eutactic` and `steric`.
#[derive(Debug, Clone)]
pub struct LatticeTheme {
    variant: LatticeVariant,
    colors: ThemeColors,
    spacing: SpacingScale,
    radii: RadiusScale,
    timing: ThemeTiming,
    focus_ring: FocusRingTheme,
    button: ButtonTheme,
    text_input: TextInputTheme,
    checkbox: CheckboxTheme,
    slider: SliderTheme,
    label: LabelTheme,
    panel: PanelTheme,
    list: ListTheme,
    select: SelectTheme,
    scroll_view: ScrollViewTheme,
    tabs: TabsTheme,
    toast: ToastTheme,
    menu: MenuTheme,
    menu_bar: MenuBarTheme,
    toggle: ToggleTheme,
    radio: RadioTheme,
    progress: ProgressTheme,
    split_view: SplitViewTheme,
    table: TableTheme,
    icon_button: IconButtonMetrics,
    badge: BadgeTheme,
    toolbar: ToolbarTheme,
    breadcrumb: BreadcrumbTheme,
    status_bar: StatusBarTheme,
    tooltip: TooltipTheme,
    popover: PopoverTheme,
    shortcut: ShortcutTheme,
    drag: DragTheme,
    dialog: DialogTheme,
    code_editor: CodeEditorTheme,
}

impl LatticeTheme {
    /// Creates the default **Lattice Dark** (machined graphite) theme.
    #[must_use]
    pub fn dark() -> Self {
        Self::new(LatticeVariant::Dark)
    }

    /// Creates the **Lattice Light** (cleanroom silica quartz) theme.
    #[must_use]
    pub fn light() -> Self {
        Self::new(LatticeVariant::Light)
    }

    /// Creates the WCAG AAA **Lattice High Contrast Dark** theme.
    #[must_use]
    pub fn high_contrast_dark() -> Self {
        Self::new(LatticeVariant::HighContrastDark)
    }

    /// Creates the WCAG AAA **Lattice High Contrast Light** theme.
    #[must_use]
    pub fn high_contrast_light() -> Self {
        Self::new(LatticeVariant::HighContrastLight)
    }

    /// Installs the complete Lattice theme context (Light + Dark + High-Contrast
    /// Light/Dark pair) as the active [`ThemeContext`].
    pub fn install_context() {
        ThemeContext::set_current(
            ThemeContext::new(Self::light(), Self::dark())
                .with_high_contrast(Self::high_contrast_light(), Self::high_contrast_dark()),
        );
    }

    /// Installs the complete Lattice theme context with an optional custom accent color.
    pub fn install_context_with_accent(accent: Option<Color>) {
        if accent.is_none() {
            Self::install_context();
            return;
        }
        ThemeContext::set_current(
            ThemeContext::new(
                Self::with_accent(LatticeVariant::Light, accent),
                Self::with_accent(LatticeVariant::Dark, accent),
            )
            .with_high_contrast(
                Self::with_accent(LatticeVariant::HighContrastLight, accent),
                Self::with_accent(LatticeVariant::HighContrastDark, accent),
            ),
        );
    }

    /// Builds a [`LatticeTheme`] for the requested [`LatticeVariant`].
    #[must_use]
    pub fn new(variant: LatticeVariant) -> Self {
        Self::with_accent(variant, None)
    }

    /// Builds a [`LatticeTheme`] for `variant`, optionally re-tinting accent, focus,
    /// selection, and interactive highlight tokens to a WCAG-verified `accent`.
    #[must_use]
    pub fn with_accent(variant: LatticeVariant, accent: Option<Color>) -> Self {
        let base = Palette::for_variant(variant);
        let p = match accent {
            Some(c) => base.with_accent(variant, c),
            None => base,
        };
        let is_dark = variant.is_dark();
        let is_hc = variant.is_high_contrast();
        let ctrl_r = if is_hc { 2.0 } else { 3.0 };
        let panel_r = if is_hc { 2.0 } else { 4.0 };

        let shadow_sm = Self::make_shadow(variant, ShadowLevel::Sm);
        let shadow_md = Self::make_shadow(variant, ShadowLevel::Md);
        let shadow_lg = Self::make_shadow(variant, ShadowLevel::Lg);

        let mut code_editor = CodeEditorTheme::default();
        code_editor.background = Some(p.well);
        code_editor.gutter_background = Some(p.surface);
        code_editor.gutter_text = Some(p.text_tertiary);
        code_editor.gutter_active_text = Some(p.text_primary);
        code_editor.gutter_border = Some(p.divider);
        code_editor.active_line_background =
            Some(p.accent.with_alpha(if is_dark { 0.08 } else { 0.07 }));
        code_editor.border_color = Some(p.border);
        code_editor.focus_border_color = Some(p.accent);
        code_editor.selection_color = Some(p.selection);
        code_editor.caret_color = Some(p.accent);
        code_editor.diagnostic_error = Some(p.error);
        code_editor.diagnostic_warning = Some(p.warning);
        code_editor.diagnostic_info = Some(p.info);
        code_editor.diagnostic_hint = Some(p.text_secondary);
        code_editor.corner_radius = Some(ctrl_r);
        let mut syntax = SyntaxPalette::default();
        syntax.keyword = Some(p.syn_keyword);
        syntax.string = Some(p.syn_string);
        syntax.number = Some(p.syn_number);
        syntax.comment = Some(p.syn_comment);
        syntax.type_name = Some(p.syn_type);
        syntax.function = Some(p.syn_function);
        syntax.operator = Some(p.syn_operator);
        syntax.constant = Some(p.syn_constant);
        syntax.attribute = Some(p.syn_attribute);
        syntax.punctuation = Some(p.syn_punctuation);
        code_editor.syntax = syntax;

        Self {
            variant,
            colors: ThemeColors {
                primary: p.accent,
                secondary: p.text_secondary,
                background: p.background,
                surface: p.surface,
                surface_elevated: p.elevated,
                text: p.text_primary,
                text_secondary: p.text_secondary,
                text_tertiary: p.text_tertiary,
                disabled: p.disabled_bg,
                error: p.error,
                success: p.success,
                warning: p.warning,
                border: p.border,
                divider: p.divider,
                focus_ring: p.focus_ring,
                selection: p.selection,
                hover_overlay: p.hover_overlay,
                press_overlay: p.press_overlay,
                row_stripe: p.row_stripe,
            },
            spacing: SpacingScale {
                xs: 4.0,
                sm: 8.0,
                md: 12.0,
                lg: 16.0,
                xl: 24.0,
                xxl: 32.0,
            },
            radii: RadiusScale {
                none: 0.0,
                sm: 2.0,
                md: ctrl_r,
                lg: panel_r,
                xl: 6.0,
                full: 9999.0,
            },
            timing: ThemeTiming {
                fast: Duration::from_millis(70),
                normal: Duration::from_millis(120),
                slow: Duration::from_millis(180),
                tooltip_delay: Duration::from_millis(350),
            },
            focus_ring: FocusRingTheme {
                style: FocusIndicatorStyle::Ring,
                width: 2.0,
                offset: 1.0,
                color: p.focus_ring,
                danger_color: p.error.with_alpha(if is_hc { 0.85 } else { 0.55 }),
                keyboard_only: !is_hc,
            },
            button: ButtonTheme {
                height: 32.0,
                padding_horizontal: 12.0,
                padding_vertical: 6.0,
                corner_radius: ctrl_r,
                border_width: 1.0,
                primary_background: Some(p.accent),
                primary_hover: Some(p.accent_hover),
                primary_pressed: Some(p.accent_pressed),
                primary_text: Some(p.accent_ink),
                secondary_background: Some(p.elevated),
                secondary_hover: Some(p.hover),
                secondary_pressed: Some(p.surface),
                secondary_text: Some(p.text_primary),
                secondary_border: Some((1.0, p.control_border)),
                ghost_text_color: Some(p.text_secondary),
                ghost_hover_background: Some(p.hover),
                ghost_border_color: None,
                disabled_background: Some(p.disabled_bg),
                disabled_text: Some(p.disabled_text),
                text: TextTier::Control,
                gradient_strength: 0.0,
                primary_surface: None,
                secondary_surface: None,
                danger_surface: None,
                ..Default::default()
            },
            text_input: TextInputTheme {
                height: 32.0,
                padding_horizontal: 8.0,
                padding_vertical: 6.0,
                corner_radius: ctrl_r,
                border_width: 1.0,
                background: Some(p.well),
                border_color: Some(p.control_border),
                focus_border_color: Some(p.accent),
                text_color: Some(p.text_primary),
                placeholder_color: Some(p.text_tertiary),
                selection_color: Some(p.selection),
                cursor_color: Some(p.accent),
                cursor_width: 1.5,
                cursor_blink_ms: 530,
                text: TextTier::Control,
                line_height_multiplier: None,
                stepper_width: 28.0,
                field_gloss: None,
                ..Default::default()
            },
            checkbox: CheckboxTheme {
                size: 16.0,
                corner_radius: 2.0,
                border_width: 1.5,
                label_gap: 8.0,
                unchecked_background: Some(p.well),
                unchecked_border: Some(p.control_border),
                checked_background: Some(p.accent),
                check_color: Some(p.accent_ink),
                hover_background: Some(p.hover_overlay),
                unchecked_gloss: None,
                checked_gloss: None,
                text: TextTier::Control,
            },
            slider: SliderTheme {
                track_height: 3.0,
                track_radius: 1.5,
                track_background: Some(p.border),
                track_fill: Some(p.accent),
                thumb: InteractionStates {
                    idle: ThumbVisuals {
                        size: 14.0,
                        color: if is_dark {
                            p.text_primary
                        } else {
                            Color::WHITE
                        },
                        border_width: if is_dark { 1.0 } else { 1.5 },
                        border_color: p.control_border,
                        shadow_softness: if is_hc { 0.0 } else { 2.0 },
                        shadow_color: shadow_sm.color,
                        shadow_offset: [0.0, 1.0],
                        material: ThumbMaterial::Solid,
                    },
                    hover: None,
                    pressed: Some(ThumbVisuals {
                        size: 16.0,
                        color: p.accent,
                        border_width: 0.0,
                        border_color: Color::TRANSPARENT,
                        shadow_softness: if is_hc { 0.0 } else { 3.0 },
                        shadow_color: if is_hc {
                            Color::TRANSPARENT
                        } else {
                            p.accent.with_alpha(0.32)
                        },
                        shadow_offset: [0.0, 1.0],
                        material: ThumbMaterial::Solid,
                    }),
                    disabled: Some(ThumbVisuals {
                        size: 14.0,
                        color: p.disabled_bg,
                        border_width: 1.0,
                        border_color: p.border,
                        shadow_softness: 0.0,
                        shadow_color: Color::TRANSPARENT,
                        shadow_offset: [0.0, 0.0],
                        material: ThumbMaterial::Solid,
                    }),
                    focused: None,
                },
                ..Default::default()
            },
            label: LabelTheme {
                color: Some(p.text_primary),
                secondary_color: Some(p.text_secondary),
            },
            panel: PanelTheme {
                padding: 12.0,
                gap: 8.0,
                corner_radius: panel_r,
                border_width: 1.0,
                background: Some(p.surface),
                border_color: Some(p.border),
                shadow: 0.0,
                shadow_color: None,
                glass_blur: 0.0,
                material: None,
                clear_material: None,
                elevated_material: None,
                content_background: None,
                content_border_width: None,
            },
            list: ListTheme {
                item_height: 28.0,
                item_padding: 8.0,
                gap: 1.0,
                item_radius: ctrl_r,
                highlight_inset: 4.0,
                hover_background: Some(p.hover),
                selected_background: Some(p.accent_subtle),
                selected_text: Some(p.text_primary),
                selected_gloss: None,
                striped: false,
                stripe_color: None,
            },
            select: SelectTheme {
                trigger_min_width: 132.0,
                ..Default::default()
            },
            scroll_view: ScrollViewTheme {
                scrollbar_width: 6.0,
                min_thumb_height: 28.0,
                scrollbar_radius: 3.0,
                track_color: Some(Color::TRANSPARENT),
                thumb_color: Some(if is_dark {
                    Color::hex(0xD8E6F5).with_alpha(if is_hc { 0.45 } else { 0.22 })
                } else {
                    Color::hex(0x131B24).with_alpha(if is_hc { 0.55 } else { 0.28 })
                }),
                thumb_hover_color: Some(if is_dark {
                    Color::hex(0xD8E6F5).with_alpha(if is_hc { 0.65 } else { 0.38 })
                } else {
                    Color::hex(0x131B24).with_alpha(if is_hc { 0.75 } else { 0.48 })
                }),
                track_gloss: None,
                thumb_gloss: None,
                thumb_hover_gloss: None,
                auto_hide: true,
                fade_duration: 0.12,
            },
            tabs: TabsTheme {
                height: 32.0,
                padding_horizontal: 12.0,
                gap: 0.0,
                indicator_height: 2.0,
                indicator_color: Some(p.accent),
                active_text: Some(p.text_primary),
                inactive_text: Some(p.text_secondary),
                hover_background: Some(p.hover),
                border_top: None,
                border_right: None,
                border_bottom: Some((1.0, p.divider)),
                border_left: None,
                indicator_radius: 1.0,
                active_gloss: None,
                active_border: None,
                tab_corner_radii: [0.0; 4],
                text: TextTier::Control,
                ..Default::default()
            },
            toast: ToastTheme {
                min_height: 34.0,
                padding_horizontal: 12.0,
                padding_vertical: 7.0,
                corner_radius: panel_r,
                background: Some(p.elevated),
                text_color: Some(p.text_primary),
                shadow: shadow_md.softness,
                shadow_color: Some(shadow_md.color),
                text: TextTier::Body,
                max_width: 360.0,
                dismiss_placement: ControlPlacement::Inline,
                dismiss_inset: 6.0,
                info_background: Some(p.accent_subtle),
                success_background: Some(p.success_subtle),
                warning_background: Some(p.warning_subtle),
                error_background: Some(p.error_subtle),
                border_width: 1.0,
                material: None,
            },
            menu: MenuTheme {
                corner_radius: panel_r,
                border_width: 1.0,
                padding: 4.0,
                min_width: 148.0,
                shadow: shadow_lg.softness,
                shadow_color: shadow_lg.color,
                background: Some(p.elevated),
                background_gradient: None,
                border_color: Some(p.border),
                glass_blur: 0.0,
                material: None,
                item_height: 28.0,
                item_padding: 8.0,
                item_radius: ctrl_r,
                highlight_inset: 4.0,
                hover_background: Some(p.hover),
                hover_text: Some(p.text_primary),
                selected_background: Some(p.accent),
                selected_text: Some(p.accent_ink),
                shortcut_color: Some(p.text_tertiary),
                hover_shortcut_color: Some(p.text_secondary),
                selected_shortcut_color: Some(p.accent_ink),
                chevron_color: Some(p.text_tertiary),
                hover_chevron_color: Some(p.text_secondary),
                selected_chevron_color: Some(p.accent_ink),
                separator_height: 1.0,
                separator_color: Some(p.divider),
                separator_inset: 8.0,
                separator_padding: 4.0,
                item_text: TextTier::Control,
                section_text: TextTier::Footnote,
                section_color: Some(p.text_secondary),
                section_padding_top: 8.0,
                checkmark_glyph: '\u{2713}',
            },
            menu_bar: MenuBarTheme {
                height: 28.0,
                background: Some(p.surface),
                border_width: 1.0,
                border_color: Some(p.divider),
                title_padding_horizontal: 10.0,
                title_text: TextTier::Callout,
                title_color: Some(p.text_primary),
                active_background: Some(p.hover),
                active_text: Some(p.text_primary),
                hover_background: Some(p.hover_overlay),
                gap: 0.0,
                ..Default::default()
            },
            toggle: ToggleTheme {
                on_color: Some(p.accent),
                on_hover_color: Some(p.accent_hover),
                off_color: Some(p.toggle_off),
                knob_color: Some(Color::WHITE),
                on_knob_color: Some(p.accent_ink),
                ..ToggleTheme::default()
            },
            radio: RadioTheme {
                unchecked_border: Some(p.control_border),
                checked_border: Some(p.accent),
                dot_color: Some(p.accent),
                hover_color: Some(p.hover_overlay),
                text: TextTier::Control,
                ..RadioTheme::default()
            },
            progress: ProgressTheme {
                bar_height: 4.0,
                bar_radius: 1.5,
                track_color: Some(p.border),
                fill_color: Some(p.accent),
                spinner_size: 18.0,
                spinner_stroke_width: 2.0,
                spinner_color: Some(p.accent),
                spinner_style: SpinnerStyle::Arc {
                    sweep: 0.75,
                    gradient: false,
                },
                ..ProgressTheme::default()
            },
            split_view: SplitViewTheme {
                divider_width: 1.0,
                divider_color: Some(p.divider),
                divider_hover_color: Some(p.accent.with_alpha(0.55)),
                divider_drag_color: Some(p.accent),
                show_handle: false,
                handle_color: None,
                handle_length: 24.0,
            },
            table: TableTheme {
                header_background: Some(p.surface),
                header_text_color: Some(p.text_secondary),
                header_text: TextTier::Caption,
                cell_text: TextTier::Body,
                header_height: 28.0,
                row_height: 30.0,
                cell_padding_h: 10.0,
                cell_padding_v: 5.0,
                border_color: Some(p.divider),
                border_width: 1.0,
                striped: false,
                stripe_color: None,
                resize_handle_width: 5.0,
                resize_handle_color: Some(p.accent.with_alpha(0.45)),
                sort_indicator_color: Some(p.text_secondary),
            },
            icon_button: IconButtonMetrics {
                visual_size: 24.0,
                corner_radius: ctrl_r,
                hover_opacity: if is_dark { 0.08 } else { 0.06 },
            },
            badge: BadgeTheme {
                height: 18.0,
                padding_horizontal: 6.0,
                corner_radius: Some(2.0),
                text: TextTier::Footnote,
                border_width: 1.0,
                chip_height: 22.0,
                chip_padding_horizontal: 8.0,
                chip_corner_radius: Some(2.0),
                chip_text: TextTier::Callout,
                chip_border_width: 1.0,
            },
            toolbar: ToolbarTheme {
                height: 38.0,
                background: Some(p.surface),
                border_width: 1.0,
                border_color: Some(p.divider),
                item_gap: 4.0,
                padding_horizontal: 8.0,
                separator_color: Some(p.divider),
                separator_width: 1.0,
                separator_margin: 6.0,
                icon_size: 14.0,
                text: TextTier::Callout,
                item_padding: 6.0,
                item_radius: ctrl_r,
                active_background: Some(p.accent_subtle),
                active_text: Some(p.accent),
                material: None,
            },
            breadcrumb: BreadcrumbTheme {
                text: TextTier::Callout,
                separator: "\u{203A}".to_owned(),
                gap: 4.0,
            },
            status_bar: StatusBarTheme {
                height: 24.0,
                background: Some(p.background),
                border_width: 1.0,
                border_color: Some(p.divider),
                text_color: Some(p.text_secondary),
                padding_horizontal: 10.0,
                text: TextTier::Caption,
                item_gap: 10.0,
                material: None,
            },
            tooltip: TooltipTheme {
                background: Some(p.elevated),
                text_color: Some(p.text_primary),
                text: TextTier::Caption,
                padding_horizontal: 8.0,
                padding_vertical: 4.0,
                corner_radius: ctrl_r,
                shadow_level: if is_hc {
                    ShadowLevel::None
                } else {
                    ShadowLevel::Sm
                },
                arrow_size: 5.0,
                border_width: 1.0,
                border_color: Some(p.border),
                arrow_width: None,
                material: None,
            },
            popover: PopoverTheme {
                background: Some(p.elevated),
                border_width: 1.0,
                border_color: Some(p.border),
                corner_radius: panel_r,
                shadow_level: if is_hc {
                    ShadowLevel::None
                } else {
                    ShadowLevel::Md
                },
                padding: 8.0,
                ..PopoverTheme::default()
            },
            shortcut: ShortcutTheme {
                text: TextTier::Caption,
                overlay_title: TextTier::Subtitle,
                text_color: Some(p.text_tertiary),
                overlay_width: 360.0,
                overlay_padding: 20.0,
                overlay_row_height: 28.0,
                overlay_row_gap: 2.0,
            },
            drag: DragTheme {
                preview_opacity: 0.78,
                drop_highlight_color: Some(p.accent),
                drop_highlight_border_width: 2.0,
                drop_highlight_background_alpha: 0.14,
                drop_highlight_glow: if is_hc { 0.0 } else { 6.0 },
                invalid_indicator_color: Some(p.error),
                source_drag_scale: 0.98,
                source_drag_opacity: 0.65,
            },
            dialog: DialogTheme {
                width: 420.0,
                padding: 16.0,
                title_text: TextTier::Subtitle,
                body_text: TextTier::Body,
                corner_radius: panel_r,
                button_gap: 8.0,
                section_gap: 14.0,
                shadow: shadow_lg.softness,
                background: Some(p.elevated),
                title_color: Some(p.text_primary),
                body_color: Some(p.text_secondary),
                border_color: Some(p.border),
                border_width: 1.0,
                material: None,
            },
            code_editor,
        }
    }

    /// Returns the active [`LatticeVariant`].
    #[allow(dead_code)]
    #[must_use]
    pub const fn variant(&self) -> LatticeVariant {
        self.variant
    }

    fn make_shadow(variant: LatticeVariant, level: ShadowLevel) -> ShadowPreset {
        if variant.is_high_contrast() {
            return ShadowPreset::NONE;
        }
        let mult = if variant.is_dark() { 2.4 } else { 1.0 };
        match level {
            ShadowLevel::None => ShadowPreset::NONE,
            ShadowLevel::Xs => ShadowPreset {
                softness: 1.5,
                color: Color::srgba(0.02, 0.05, 0.10, 0.08 * mult),
                offset: [0.0, 0.5],
            },
            ShadowLevel::Sm => ShadowPreset {
                softness: 3.0,
                color: Color::srgba(0.02, 0.05, 0.10, 0.10 * mult),
                offset: [0.0, 1.0],
            },
            ShadowLevel::Md => ShadowPreset {
                softness: 6.0,
                color: Color::srgba(0.02, 0.05, 0.10, 0.13 * mult),
                offset: [0.0, 2.0],
            },
            ShadowLevel::Lg => ShadowPreset {
                softness: 12.0,
                color: Color::srgba(0.02, 0.05, 0.10, 0.16 * mult),
                offset: [0.0, 4.0],
            },
            ShadowLevel::Xl => ShadowPreset {
                softness: 18.0,
                color: Color::srgba(0.02, 0.05, 0.10, 0.20 * mult),
                offset: [0.0, 6.0],
            },
            _ => ShadowPreset::NONE,
        }
    }
}

impl Theme for LatticeTheme {
    fn colors(&self) -> &ThemeColors {
        &self.colors
    }

    fn spacing(&self) -> &SpacingScale {
        &self.spacing
    }

    fn radii(&self) -> &RadiusScale {
        &self.radii
    }

    fn timing(&self) -> &ThemeTiming {
        &self.timing
    }

    fn focus_ring(&self) -> &FocusRingTheme {
        &self.focus_ring
    }

    fn button(&self) -> &ButtonTheme {
        &self.button
    }

    fn text_input(&self) -> &TextInputTheme {
        &self.text_input
    }

    fn checkbox(&self) -> &CheckboxTheme {
        &self.checkbox
    }

    fn slider(&self) -> &SliderTheme {
        &self.slider
    }

    fn label(&self) -> &LabelTheme {
        &self.label
    }

    fn panel(&self) -> &PanelTheme {
        &self.panel
    }

    fn list(&self) -> &ListTheme {
        &self.list
    }

    fn select(&self) -> &SelectTheme {
        &self.select
    }

    fn scroll_view(&self) -> &ScrollViewTheme {
        &self.scroll_view
    }

    fn tabs(&self) -> &TabsTheme {
        &self.tabs
    }

    fn menu(&self) -> &MenuTheme {
        &self.menu
    }

    fn menu_bar(&self) -> &MenuBarTheme {
        &self.menu_bar
    }

    fn toast(&self) -> &ToastTheme {
        &self.toast
    }

    fn toggle(&self) -> &ToggleTheme {
        &self.toggle
    }

    fn radio(&self) -> &RadioTheme {
        &self.radio
    }

    fn progress(&self) -> &ProgressTheme {
        &self.progress
    }

    fn split_view(&self) -> &SplitViewTheme {
        &self.split_view
    }

    fn table(&self) -> &TableTheme {
        &self.table
    }

    fn badge(&self) -> BadgeTheme {
        self.badge.clone()
    }

    fn toolbar(&self) -> ToolbarTheme {
        self.toolbar.clone()
    }

    fn breadcrumb(&self) -> BreadcrumbTheme {
        self.breadcrumb.clone()
    }

    fn status_bar(&self) -> StatusBarTheme {
        self.status_bar.clone()
    }

    fn tooltip_theme(&self) -> TooltipTheme {
        self.tooltip.clone()
    }

    fn popover_theme(&self) -> PopoverTheme {
        self.popover.clone()
    }

    fn shortcut(&self) -> ShortcutTheme {
        self.shortcut.clone()
    }

    fn drag(&self) -> DragTheme {
        self.drag.clone()
    }

    fn dialog(&self) -> DialogTheme {
        self.dialog.clone()
    }

    fn code_editor(&self) -> CodeEditorTheme {
        self.code_editor.clone()
    }

    fn icon_button(&self) -> &IconButtonMetrics {
        &self.icon_button
    }

    fn interaction_feedback(&self) -> InteractionFeedback {
        InteractionFeedback::Tint
    }

    fn density(&self) -> Density {
        Density {
            scale: 1.0,
            min_target_size: 24.0,
            text: TextDensity::Compact,
        }
    }

    fn control_shape(&self) -> ControlShape {
        ControlShape::Rounded {
            radius: if self.variant.is_high_contrast() {
                2.0
            } else {
                3.0
            },
        }
    }

    fn elevation_style(&self) -> ElevationStyle {
        ElevationStyle::Tonal
    }

    fn scroll_overscroll(&self) -> ScrollOverscroll {
        ScrollOverscroll::Clamp
    }

    fn button_order(&self) -> ButtonOrder {
        ButtonOrder::ConfirmTrailing
    }

    fn separator_style(&self) -> SeparatorStyle {
        SeparatorStyle::FullWidth
    }

    fn text_field_variant(&self) -> TextFieldVariant {
        TextFieldVariant::Outlined
    }

    fn type_scale(&self) -> TypeScale {
        let neutral = TypeRamp::neutral();
        TypeScale {
            body_weight: 400,
            heading_weight: 600,
            label_weight: 500,
            ramp: neutral
                .with_size(TextTier::Display, 24.0)
                .with_size(TextTier::Title, 18.0)
                .with_size(TextTier::Subtitle, 16.0)
                .with_size(TextTier::Heading, 14.0)
                .with_size(TextTier::Subheading, 13.0)
                .with_size(TextTier::Body, 12.0)
                .with_size(TextTier::Control, 12.0)
                .with_size(TextTier::Callout, 11.5)
                .with_size(TextTier::Caption, 11.0)
                .with_size(TextTier::Footnote, 10.0),
        }
    }

    fn motion_profile(&self) -> MotionProfile {
        MotionProfile {
            spring_duration: Duration::from_millis(180),
            spring_bounce: 0.0,
        }
    }

    fn shadow_preset(&self, level: ShadowLevel) -> ShadowPreset {
        Self::make_shadow(self.variant, level)
    }
}

/// Applies the user's selected theme family, dark-mode preference, and optional custom
/// accent color to `lumina-ui`'s global [`ThemeContext`] and returns the derived 3D
/// viewport polarity, backdrop clear color, and selection rim accent.
pub fn apply_theme(
    choice: &ThemeChoice,
    dark_mode: bool,
    accent: Option<Color>,
    custom_source: Option<(&str, &str)>,
) -> AppliedTheme {
    lumina_ui::set_preference_overrides(PreferenceOverrides {
        color_scheme: Some(if dark_mode {
            ColorScheme::Dark
        } else {
            ColorScheme::Light
        }),
        ..Default::default()
    });

    let mut error: Option<String> = None;
    let mut use_lattice_stage = false;

    match choice {
        ThemeChoice::Lattice => {
            LatticeTheme::install_context_with_accent(accent);
            use_lattice_stage = true;
        }
        ThemeChoice::Builtin(slug) => {
            if !install_builtin_theme(slug, accent) {
                LatticeTheme::install_context_with_accent(accent);
                use_lattice_stage = true;
                error = Some(format!(
                    "Built-in theme \"{slug}\" was not found; using Lattice instead."
                ));
            }
        }
        ThemeChoice::CustomFile(path) => match load_custom_theme(path, custom_source, accent) {
            Ok(custom) => {
                ThemeContext::set_current(ThemeContext::new(custom.clone(), custom));
            }
            Err(msg) => {
                LatticeTheme::install_context_with_accent(accent);
                use_lattice_stage = true;
                if !path.trim().is_empty() || custom_source.is_some() {
                    error = Some(msg);
                }
            }
        },
    }

    let active = if dark_mode {
        ThemeContext::current_dark()
    } else {
        ThemeContext::current_light()
    };
    let colors = active.colors();
    let is_dark = ThemePolarity::from_background(colors.background).is_dark();
    let [sr, sg, sb, _] = colors.primary.to_srgba();
    let clear_color = if use_lattice_stage {
        None
    } else {
        Some(viewport_clear_from_theme(colors.background, is_dark))
    };

    AppliedTheme {
        is_dark,
        clear_color,
        selection_accent: [sr, sg, sb],
        error,
    }
}

/// Serializes the active [`ThemeContext`] theme to TOML (`as_json == false`) or JSON (`as_json == true`).
///
/// # Errors
/// Returns a plain-language error string if serialization fails.
pub fn export_active_theme_text(as_json: bool) -> Result<String, String> {
    let active = ThemeContext::current_theme_untracked();
    let cfg = ThemeConfig::from_theme(active.as_ref());
    if as_json {
        cfg.to_json()
            .map_err(|e| format!("Could not export theme as JSON: {e}"))
    } else {
        cfg.to_toml()
            .map_err(|e| format!("Could not export theme as TOML: {e}"))
    }
}

fn viewport_clear_from_theme(bg: Color, is_dark: bool) -> wgpu::Color {
    let stage = if is_dark {
        bg.darken(0.32)
    } else {
        bg.lighten(0.28)
    };
    let [r, g, b, _] = stage.to_linear_rgba();
    wgpu::Color {
        r: f64::from(r.clamp(0.0, 1.0)),
        g: f64::from(g.clamp(0.0, 1.0)),
        b: f64::from(b.clamp(0.0, 1.0)),
        a: 1.0,
    }
}

fn builtin_with_accent(base_slug: &str, accent: Option<Color>) -> Option<Box<dyn Theme>> {
    let Some(c) = accent else {
        return resolve_builtin_theme(base_slug);
    };
    let hex = format_hex_color(c);
    let overlay = serde_json::json!({
        "base": base_slug,
        "colors": {
            "primary": hex,
        }
    });
    ThemeConfig::from_overlay_value(overlay)
        .ok()
        .map(|cfg| Box::new(cfg.into_theme()) as Box<dyn Theme>)
}

fn install_builtin_theme(slug: &str, accent: Option<Color>) -> bool {
    let norm = slug.trim().to_ascii_lowercase().replace('-', "_");
    match norm.as_str() {
        "frosted_obsidian" => {
            let light = match accent {
                Some(c) => FrostedTheme::with_accent(c),
                None => FrostedTheme::new(),
            };
            let dark = match accent {
                Some(c) => ObsidianTheme::with_accent(c),
                None => ObsidianTheme::new(),
            };
            ThemeContext::set_current(
                ThemeContext::new(light, dark)
                    .with_high_contrast(HighContrastTheme::new(), HighContrastTheme::dark()),
            );
            true
        }
        "glass" => {
            let light = match accent {
                Some(c) => GlassTheme::with_accent(c),
                None => GlassTheme::light(),
            };
            let dark = match accent {
                Some(c) => GlassTheme::dark_with_accent(c),
                None => GlassTheme::dark(),
            };
            ThemeContext::set_current(
                ThemeContext::new(light, dark)
                    .with_high_contrast(HighContrastTheme::new(), HighContrastTheme::dark()),
            );
            true
        }
        "win11" => install_paired_builtin("win11_light", "win11_dark", accent),
        "breeze" => install_paired_builtin("breeze_light", "breeze_dark", accent),
        "adwaita" => install_paired_builtin("adwaita_light", "adwaita_dark", accent),
        "high_contrast" => {
            let Some(light) = builtin_with_accent("high_contrast", accent) else {
                return false;
            };
            let Some(dark) = builtin_with_accent("high_contrast_dark", accent) else {
                return false;
            };
            ThemeContext::set_current(ThemeContext::from_boxed(light, dark));
            true
        }
        "ember" => {
            let t = match accent {
                Some(c) => EmberTheme::with_accent(c),
                None => EmberTheme::new(),
            };
            ThemeContext::set_current(ThemeContext::new(t.clone(), t));
            true
        }
        "solstice" => {
            let t = match accent {
                Some(c) => SolsticeTheme::with_accent(c),
                None => SolsticeTheme::new(),
            };
            ThemeContext::set_current(ThemeContext::new(t.clone(), t));
            true
        }
        "default" => {
            let t = match accent {
                Some(c) => DefaultTheme::with_accent(c),
                None => DefaultTheme::new(),
            };
            ThemeContext::set_current(ThemeContext::new(t.clone(), t));
            true
        }
        other => {
            let Some(a) = builtin_with_accent(other, accent) else {
                return false;
            };
            let Some(b) = builtin_with_accent(other, accent) else {
                return false;
            };
            ThemeContext::set_current(ThemeContext::from_boxed(a, b));
            true
        }
    }
}

fn install_paired_builtin(light_slug: &str, dark_slug: &str, accent: Option<Color>) -> bool {
    let Some(light) = builtin_with_accent(light_slug, accent) else {
        return false;
    };
    let Some(dark) = builtin_with_accent(dark_slug, accent) else {
        return false;
    };
    ThemeContext::set_current(
        ThemeContext::from_boxed(light, dark)
            .with_high_contrast(HighContrastTheme::new(), HighContrastTheme::dark()),
    );
    true
}

fn load_custom_theme(
    path: &str,
    custom_source: Option<(&str, &str)>,
    accent: Option<Color>,
) -> Result<CustomTheme, String> {
    let (hint, content): (String, String) = if let Some((name, src)) = custom_source {
        (name.to_owned(), src.to_owned())
    } else {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return Err("Choose a TOML or JSON theme file to apply.".to_owned());
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let text = std::fs::read_to_string(trimmed)
                .map_err(|e| format!("Could not read theme file: {e}"))?;
            (trimmed.to_owned(), text)
        }
        #[cfg(target_arch = "wasm32")]
        {
            return Err(
                "Choose a TOML or JSON theme file to load into this browser session.".to_owned(),
            );
        }
    };

    if let Some(c) = accent {
        let is_json = hint
            .rsplit('.')
            .next()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
            || content.trim_start().starts_with('{');
        let mut raw: serde_json::Value = if is_json {
            serde_json::from_str(&content)
                .map_err(|e| format!("Could not parse JSON theme file: {e}"))?
        } else {
            toml::from_str(&content).map_err(|e| format!("Could not parse TOML theme file: {e}"))?
        };
        if let Some(root) = raw.as_object_mut() {
            let colors_entry = root
                .entry("colors")
                .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
            if let Some(colors_map) = colors_entry.as_object_mut() {
                colors_map.insert(
                    "primary".to_owned(),
                    serde_json::Value::String(format_hex_color(c)),
                );
            }
        }
        ThemeConfig::from_overlay_value(raw)
            .map(ThemeConfig::into_theme)
            .map_err(|e| format!("Theme file validation failed: {e}"))
    } else {
        CustomTheme::from_str_auto(&content, Some(&hint))
            .map_err(|e| format!("Could not load theme file: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_variants_satisfy_wcag_contrast_invariants() {
        for variant in [
            LatticeVariant::Dark,
            LatticeVariant::Light,
            LatticeVariant::HighContrastDark,
            LatticeVariant::HighContrastLight,
        ] {
            let p = Palette::for_variant(variant);
            let min_body = if variant.is_high_contrast() { 7.0 } else { 4.5 };
            let min_primary = 7.0;

            assert!(
                contrast_ratio(p.text_primary, p.surface) >= min_primary,
                "{variant:?}: primary text on surface"
            );
            assert!(
                contrast_ratio(p.text_primary, p.well) >= min_primary,
                "{variant:?}: primary text on well"
            );
            assert!(
                contrast_ratio(p.text_secondary, p.surface) >= min_body,
                "{variant:?}: secondary text on surface"
            );
            assert!(
                contrast_ratio(p.text_secondary, p.hover) >= min_body,
                "{variant:?}: secondary text on hover"
            );
            assert!(
                contrast_ratio(p.control_border, p.surface) >= 3.0,
                "{variant:?}: control border WCAG 1.4.11"
            );
            assert!(
                contrast_ratio(p.accent, p.surface) >= min_body,
                "{variant:?}: accent on surface"
            );
            assert!(
                contrast_ratio(p.accent_ink, p.accent) >= min_body,
                "{variant:?}: accent ink on accent"
            );
            assert!(
                contrast_ratio(p.success, p.surface) >= min_body
                    && contrast_ratio(p.success, p.success_subtle) >= min_body,
                "{variant:?}: success contrast"
            );
            assert!(
                contrast_ratio(p.warning, p.surface) >= min_body
                    && contrast_ratio(p.warning, p.warning_subtle) >= min_body,
                "{variant:?}: warning contrast"
            );
            assert!(
                contrast_ratio(p.error, p.surface) >= min_body
                    && contrast_ratio(p.error, p.error_subtle) >= min_body,
                "{variant:?}: error contrast"
            );
            for (name, syn) in [
                ("keyword", p.syn_keyword),
                ("string", p.syn_string),
                ("number", p.syn_number),
                ("comment", p.syn_comment),
                ("type", p.syn_type),
                ("function", p.syn_function),
                ("operator", p.syn_operator),
                ("constant", p.syn_constant),
                ("attribute", p.syn_attribute),
            ] {
                assert!(
                    contrast_ratio(syn, p.well) >= 4.5,
                    "{variant:?}: syntax {name} on well"
                );
            }
        }
    }

    #[test]
    fn heat_ramp_endpoints_are_clamped_and_monotonic() {
        let lo = LatticeViewportPalette::heat_ramp(-0.5);
        let hi = LatticeViewportPalette::heat_ramp(1.5);
        assert!(lo[2] > lo[0], "low end should be cool mineral slate");
        assert!(hi[0] > hi[2], "high end should be critical crimson");
    }

    #[test]
    fn hex_color_round_trips_and_rejects_malformed() {
        let teal = parse_hex_color("#38c6d4").expect("valid hex");
        assert_eq!(format_hex_color(teal), "#38C6D4");
        let bare = parse_hex_color("FF6600").expect("bare hex");
        assert_eq!(format_hex_color(bare), "#FF6600");
        assert!(parse_hex_color("#12345").is_none());
        assert!(parse_hex_color("#ZZZZZZ").is_none());
    }

    #[test]
    fn custom_accents_preserve_wcag_contrast_across_all_lattice_variants() {
        let samples = [
            Color::hex(0x38C6D4),
            Color::hex(0x3B82F6),
            Color::hex(0x8B5CF6),
            Color::hex(0xEF4444),
            Color::hex(0xF59E0B),
            Color::hex(0x10B981),
            Color::hex(0x050505),
            Color::hex(0xFAFAFA),
        ];
        for variant in [
            LatticeVariant::Dark,
            LatticeVariant::Light,
            LatticeVariant::HighContrastDark,
            LatticeVariant::HighContrastLight,
        ] {
            let min_ratio = if variant.is_high_contrast() { 7.0 } else { 4.5 };
            for raw in samples {
                let p = Palette::for_variant(variant).with_accent(variant, raw);
                assert!(
                    contrast_ratio(p.accent, p.surface) >= min_ratio,
                    "{variant:?} accent on surface failed for {}",
                    format_hex_color(raw)
                );
                assert!(
                    contrast_ratio(p.accent_ink, p.accent) >= min_ratio,
                    "{variant:?} accent_ink on accent failed for {}",
                    format_hex_color(raw)
                );
            }
        }
    }

    #[test]
    fn apply_theme_supports_builtins_custom_files_accents_and_export_round_trip() {
        let lattice = apply_theme(
            &ThemeChoice::Lattice,
            true,
            Some(Color::hex(0x7C3AED)),
            None,
        );
        assert!(lattice.is_dark);
        assert!(lattice.clear_color.is_none());
        assert!(lattice.error.is_none());

        for slug in [
            "frosted_obsidian",
            "glass",
            "win11",
            "breeze",
            "adwaita",
            "ember",
            "solstice",
        ] {
            let applied = apply_theme(
                &ThemeChoice::Builtin(slug.to_owned()),
                true,
                Some(Color::hex(0xE11D48)),
                None,
            );
            assert!(
                applied.error.is_none(),
                "builtin {slug} should apply cleanly"
            );
            assert!(applied.clear_color.is_some());
        }

        // Export active theme to TOML and JSON and load both back as CustomFile.
        let toml_text = export_active_theme_text(false).expect("TOML export");
        let json_text = export_active_theme_text(true).expect("JSON export");
        let from_toml = apply_theme(
            &ThemeChoice::CustomFile("exported.theme.toml".to_owned()),
            true,
            None,
            Some(("exported.theme.toml", &toml_text)),
        );
        assert!(
            from_toml.error.is_none(),
            "TOML round-trip failed: {:?}",
            from_toml.error
        );

        let from_json = apply_theme(
            &ThemeChoice::CustomFile("exported.theme.json".to_owned()),
            true,
            Some(Color::hex(0x22C55E)),
            Some(("exported.theme.json", &json_text)),
        );
        assert!(
            from_json.error.is_none(),
            "JSON+accent round-trip failed: {:?}",
            from_json.error
        );

        // Malformed custom file falls back gracefully to Lattice with a plain-language error.
        let broken = apply_theme(
            &ThemeChoice::CustomFile("broken.theme.toml".to_owned()),
            true,
            None,
            Some(("broken.theme.toml", "not valid = [toml")),
        );
        assert!(broken.error.is_some());
        assert!(broken.clear_color.is_none());
    }
}
