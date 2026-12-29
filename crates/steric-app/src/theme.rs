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
            colors: ThemeColors::build(|c| {
                c.primary = p.accent;
                c.secondary = p.text_secondary;
                c.background = p.background;
                c.surface = p.surface;
                c.surface_elevated = p.elevated;
                c.text = p.text_primary;
                c.text_secondary = p.text_secondary;
                c.text_tertiary = p.text_tertiary;
                c.disabled = p.disabled_bg;
                c.error = p.error;
                c.success = p.success;
                c.warning = p.warning;
                c.border = p.border;
                c.divider = p.divider;
                c.focus_ring = p.focus_ring;
                c.selection = p.selection;
                c.hover_overlay = p.hover_overlay;
                c.press_overlay = p.press_overlay;
                c.row_stripe = p.row_stripe;
            }),
            spacing: SpacingScale::build(|s| {
                s.xs = 4.0;
                s.sm = 8.0;
                s.md = 12.0;
                s.lg = 16.0;
                s.xl = 24.0;
                s.xxl = 32.0;
            }),
            radii: RadiusScale::build(|r| {
                r.none = 0.0;
                r.sm = 2.0;
                r.md = ctrl_r;
                r.lg = panel_r;
                r.xl = 6.0;
                r.full = 9999.0;
            }),
            timing: ThemeTiming::build(|t| {
                t.fast = Duration::from_millis(70);
                t.normal = Duration::from_millis(120);
                t.slow = Duration::from_millis(180);
                t.tooltip_delay = Duration::from_millis(350);
            }),
            focus_ring: FocusRingTheme::build(|f| {
                f.style = FocusIndicatorStyle::Ring;
                f.width = 2.0;
                f.offset = 1.0;
                f.color = p.focus_ring;
                f.danger_color = p.error.with_alpha(if is_hc { 0.85 } else { 0.55 });
                f.keyboard_only = !is_hc;
            }),
            button: ButtonTheme::build(|b| {
                b.height = 32.0;
                b.padding_horizontal = 12.0;
                b.padding_vertical = 6.0;
                b.corner_radius = ctrl_r;
                b.border_width = 1.0;
                b.primary_background = Some(p.accent);
                b.primary_hover = Some(p.accent_hover);
                b.primary_pressed = Some(p.accent_pressed);
                b.primary_text = Some(p.accent_ink);
                b.secondary_background = Some(p.elevated);
                b.secondary_hover = Some(p.hover);
                b.secondary_pressed = Some(p.surface);
                b.secondary_text = Some(p.text_primary);
                b.secondary_border = Some((1.0, p.control_border));
                b.ghost_text_color = Some(p.text_secondary);
                b.ghost_hover_background = Some(p.hover);
                b.ghost_border_color = None;
                b.disabled_background = Some(p.disabled_bg);
                b.disabled_text = Some(p.disabled_text);
                b.text = TextTier::Control;
                b.gradient_strength = 0.0;
                b.primary_surface = None;
                b.secondary_surface = None;
                b.danger_surface = None;
            }),
            text_input: TextInputTheme::build(|ti| {
                ti.height = 32.0;
                ti.padding_horizontal = 8.0;
                ti.padding_vertical = 6.0;
                ti.corner_radius = ctrl_r;
                ti.border_width = 1.0;
                ti.background = Some(p.well);
                ti.border_color = Some(p.control_border);
                ti.focus_border_color = Some(p.accent);
                ti.text_color = Some(p.text_primary);
                ti.placeholder_color = Some(p.text_tertiary);
                ti.selection_color = Some(p.selection);
                ti.cursor_color = Some(p.accent);
                ti.cursor_width = 1.5;
                ti.cursor_blink_ms = 530;
                ti.text = TextTier::Control;
                ti.line_height_multiplier = None;
                ti.stepper_width = 28.0;
                ti.field_gloss = None;
            }),
            checkbox: CheckboxTheme::build(|cb| {
                cb.size = 16.0;
                cb.corner_radius = 2.0;
                cb.border_width = 1.5;
                cb.label_gap = 8.0;
                cb.unchecked_background = Some(p.well);
                cb.unchecked_border = Some(p.control_border);
                cb.checked_background = Some(p.accent);
                cb.check_color = Some(p.accent_ink);
                cb.hover_background = Some(p.hover_overlay);
                cb.unchecked_gloss = None;
                cb.checked_gloss = None;
                cb.text = TextTier::Control;
            }),
            slider: SliderTheme::build(|sl| {
                sl.track_height = 3.0;
                sl.track_radius = 1.5;
                sl.track_background = Some(p.border);
                sl.track_fill = Some(p.accent);
                sl.thumb = InteractionStates::uniform(ThumbVisuals::build(|tv| {
                    tv.size = 14.0;
                    tv.color = if is_dark {
                        p.text_primary
                    } else {
                        Color::WHITE
                    };
                    tv.border_width = if is_dark { 1.0 } else { 1.5 };
                    tv.border_color = p.control_border;
                    tv.shadow_softness = if is_hc { 0.0 } else { 2.0 };
                    tv.shadow_color = shadow_sm.color;
                    tv.shadow_offset = [0.0, 1.0];
                    tv.material = ThumbMaterial::Solid;
                }))
                .with(|st| {
                    st.pressed = Some(ThumbVisuals::build(|tv| {
                        tv.size = 16.0;
                        tv.color = p.accent;
                        tv.border_width = 0.0;
                        tv.border_color = Color::TRANSPARENT;
                        tv.shadow_softness = if is_hc { 0.0 } else { 3.0 };
                        tv.shadow_color = if is_hc {
                            Color::TRANSPARENT
                        } else {
                            p.accent.with_alpha(0.32)
                        };
                        tv.shadow_offset = [0.0, 1.0];
                        tv.material = ThumbMaterial::Solid;
                    }));
                    st.disabled = Some(ThumbVisuals::build(|tv| {
                        tv.size = 14.0;
                        tv.color = p.disabled_bg;
                        tv.border_width = 1.0;
                        tv.border_color = p.border;
                        tv.shadow_softness = 0.0;
                        tv.shadow_color = Color::TRANSPARENT;
                        tv.shadow_offset = [0.0, 0.0];
                        tv.material = ThumbMaterial::Solid;
                    }));
                });
            }),
            label: LabelTheme::build(|l| {
                l.color = Some(p.text_primary);
                l.secondary_color = Some(p.text_secondary);
            }),
            panel: PanelTheme::build(|pn| {
                pn.padding = 12.0;
                pn.gap = 8.0;
                pn.corner_radius = panel_r;
                pn.border_width = 1.0;
                pn.background = Some(p.surface);
                pn.border_color = Some(p.border);
                pn.shadow = 0.0;
                pn.shadow_color = None;
                pn.glass_blur = 0.0;
                pn.material = None;
                pn.clear_material = None;
                pn.elevated_material = None;
                pn.content_background = None;
                pn.content_border_width = None;
            }),
            list: ListTheme::build(|ls| {
                ls.item_height = 28.0;
                ls.item_padding = 8.0;
                ls.gap = 1.0;
                ls.item_radius = ctrl_r;
                ls.highlight_inset = 4.0;
                ls.hover_background = Some(p.hover);
                ls.selected_background = Some(p.accent_subtle);
                ls.selected_text = Some(p.text_primary);
                ls.selected_gloss = None;
                ls.striped = false;
                ls.stripe_color = None;
            }),
            select: SelectTheme::build(|sel| {
                sel.trigger_min_width = 132.0;
            }),
            scroll_view: ScrollViewTheme::build(|sv| {
                sv.scrollbar_width = 6.0;
                sv.min_thumb_height = 28.0;
                sv.scrollbar_radius = 3.0;
                sv.track_color = Some(Color::TRANSPARENT);
                sv.thumb_color = Some(if is_dark {
                    Color::hex(0xD8E6F5).with_alpha(if is_hc { 0.45 } else { 0.22 })
                } else {
                    Color::hex(0x131B24).with_alpha(if is_hc { 0.55 } else { 0.28 })
                });
                sv.thumb_hover_color = Some(if is_dark {
                    Color::hex(0xD8E6F5).with_alpha(if is_hc { 0.65 } else { 0.38 })
                } else {
                    Color::hex(0x131B24).with_alpha(if is_hc { 0.75 } else { 0.48 })
                });
                sv.track_gloss = None;
                sv.thumb_gloss = None;
                sv.thumb_hover_gloss = None;
                sv.auto_hide = true;
                sv.fade_duration = 0.12;
            }),
            tabs: TabsTheme::build(|tb| {
                tb.height = 32.0;
                tb.padding_horizontal = 12.0;
                tb.gap = 0.0;
                tb.indicator_height = 2.0;
                tb.indicator_color = Some(p.accent);
                tb.active_text = Some(p.text_primary);
                tb.inactive_text = Some(p.text_secondary);
                tb.hover_background = Some(p.hover);
                tb.border_top = None;
                tb.border_right = None;
                tb.border_bottom = Some((1.0, p.divider));
                tb.border_left = None;
                tb.indicator_radius = 1.0;
                tb.active_gloss = None;
                tb.active_border = None;
                tb.tab_corner_radii = [0.0; 4];
                tb.text = TextTier::Control;
            }),
            toast: ToastTheme::build(|ts| {
                ts.min_height = 34.0;
                ts.padding_horizontal = 12.0;
                ts.padding_vertical = 7.0;
                ts.corner_radius = panel_r;
                ts.background = Some(p.elevated);
                ts.text_color = Some(p.text_primary);
                ts.shadow = shadow_md.softness;
                ts.shadow_color = Some(shadow_md.color);
                ts.text = TextTier::Body;
                ts.max_width = 360.0;
                ts.dismiss_placement = ControlPlacement::Inline;
                ts.dismiss_inset = 6.0;
                ts.info_background = Some(p.accent_subtle);
                ts.success_background = Some(p.success_subtle);
                ts.warning_background = Some(p.warning_subtle);
                ts.error_background = Some(p.error_subtle);
                ts.border_width = 1.0;
                ts.material = None;
            }),
            menu: MenuTheme::build(|m| {
                m.corner_radius = panel_r;
                m.border_width = 1.0;
                m.padding = 4.0;
                m.min_width = 148.0;
                m.shadow = shadow_lg.softness;
                m.shadow_color = shadow_lg.color;
                m.background = Some(p.elevated);
                m.background_gradient = None;
                m.border_color = Some(p.border);
                m.glass_blur = 0.0;
                m.material = None;
                m.item_height = 28.0;
                m.item_padding = 8.0;
                m.item_radius = ctrl_r;
                m.highlight_inset = 4.0;
                m.hover_background = Some(p.hover);
                m.hover_text = Some(p.text_primary);
                m.selected_background = Some(p.accent);
                m.selected_text = Some(p.accent_ink);
                m.shortcut_color = Some(p.text_tertiary);
                m.hover_shortcut_color = Some(p.text_secondary);
                m.selected_shortcut_color = Some(p.accent_ink);
                m.chevron_color = Some(p.text_tertiary);
                m.hover_chevron_color = Some(p.text_secondary);
                m.selected_chevron_color = Some(p.accent_ink);
                m.separator_height = 1.0;
                m.separator_color = Some(p.divider);
                m.separator_inset = 8.0;
                m.separator_padding = 4.0;
                m.item_text = TextTier::Control;
                m.section_text = TextTier::Footnote;
                m.section_color = Some(p.text_secondary);
                m.section_padding_top = 8.0;
                m.checkmark_glyph = '\u{2713}';
            }),
            menu_bar: MenuBarTheme::build(|mb| {
                mb.height = 28.0;
                mb.background = Some(p.surface);
                mb.border_width = 1.0;
                mb.border_color = Some(p.divider);
                mb.title_padding_horizontal = 10.0;
                mb.title_text = TextTier::Callout;
                mb.title_color = Some(p.text_primary);
                mb.active_background = Some(p.hover);
                mb.active_text = Some(p.text_primary);
                mb.hover_background = Some(p.hover_overlay);
                mb.gap = 0.0;
            }),
            toggle: ToggleTheme::build(|tg| {
                tg.on_color = Some(p.accent);
                tg.on_hover_color = Some(p.accent_hover);
                tg.off_color = Some(p.toggle_off);
                tg.knob_color = Some(Color::WHITE);
                tg.on_knob_color = Some(p.accent_ink);
            }),
            radio: RadioTheme::build(|rd| {
                rd.unchecked_border = Some(p.control_border);
                rd.checked_border = Some(p.accent);
                rd.dot_color = Some(p.accent);
                rd.hover_color = Some(p.hover_overlay);
                rd.text = TextTier::Control;
            }),
            progress: ProgressTheme::build(|pr| {
                pr.bar_height = 4.0;
                pr.bar_radius = 1.5;
                pr.track_color = Some(p.border);
                pr.fill_color = Some(p.accent);
                pr.spinner_size = 18.0;
                pr.spinner_stroke_width = 2.0;
                pr.spinner_color = Some(p.accent);
                pr.spinner_style = SpinnerStyle::Arc {
                    sweep: 0.75,
                    gradient: false,
                };
            }),
            split_view: SplitViewTheme::build(|sp| {
                sp.divider_width = 1.0;
                sp.divider_color = Some(p.divider);
                sp.divider_hover_color = Some(p.accent.with_alpha(0.55));
                sp.divider_drag_color = Some(p.accent);
                sp.show_handle = false;
                sp.handle_color = None;
                sp.handle_length = 24.0;
            }),
            table: TableTheme::build(|tbl| {
                tbl.header_background = Some(p.surface);
                tbl.header_text_color = Some(p.text_secondary);
                tbl.header_text = TextTier::Caption;
                tbl.cell_text = TextTier::Body;
                tbl.header_height = 28.0;
                tbl.row_height = 30.0;
                tbl.cell_padding_h = 10.0;
                tbl.cell_padding_v = 5.0;
                tbl.border_color = Some(p.divider);
                tbl.border_width = 1.0;
                tbl.striped = false;
                tbl.stripe_color = None;
                tbl.resize_handle_width = 5.0;
                tbl.resize_handle_color = Some(p.accent.with_alpha(0.45));
                tbl.sort_indicator_color = Some(p.text_secondary);
            }),
            icon_button: IconButtonMetrics::build(|ib| {
                ib.visual_size = 24.0;
                ib.corner_radius = ctrl_r;
                ib.hover_opacity = if is_dark { 0.08 } else { 0.06 };
            }),
            badge: BadgeTheme::build(|bg| {
                bg.height = 18.0;
                bg.padding_horizontal = 6.0;
                bg.corner_radius = Some(2.0);
                bg.text = TextTier::Footnote;
                bg.border_width = 1.0;
                bg.chip_height = 22.0;
                bg.chip_padding_horizontal = 8.0;
                bg.chip_corner_radius = Some(2.0);
                bg.chip_text = TextTier::Callout;
                bg.chip_border_width = 1.0;
            }),
            toolbar: ToolbarTheme::build(|tb| {
                tb.height = 38.0;
                tb.background = Some(p.surface);
                tb.border_width = 1.0;
                tb.border_color = Some(p.divider);
                tb.item_gap = 4.0;
                tb.padding_horizontal = 8.0;
                tb.separator_color = Some(p.divider);
                tb.separator_width = 1.0;
                tb.separator_margin = 6.0;
                tb.icon_size = 14.0;
                tb.text = TextTier::Callout;
                tb.item_padding = 6.0;
                tb.item_radius = ctrl_r;
                tb.active_background = Some(p.accent_subtle);
                tb.active_text = Some(p.accent);
                tb.material = None;
            }),
            breadcrumb: BreadcrumbTheme::build(|bc| {
                bc.text = TextTier::Callout;
                bc.separator = "\u{203A}".to_owned();
                bc.gap = 4.0;
            }),
            status_bar: StatusBarTheme::build(|sb| {
                sb.height = 24.0;
                sb.background = Some(p.background);
                sb.border_width = 1.0;
                sb.border_color = Some(p.divider);
                sb.text_color = Some(p.text_secondary);
                sb.padding_horizontal = 10.0;
                sb.text = TextTier::Caption;
                sb.item_gap = 10.0;
                sb.material = None;
            }),
            tooltip: TooltipTheme::build(|tt| {
                tt.background = Some(p.elevated);
                tt.text_color = Some(p.text_primary);
                tt.text = TextTier::Caption;
                tt.padding_horizontal = 8.0;
                tt.padding_vertical = 4.0;
                tt.corner_radius = ctrl_r;
                tt.shadow_level = if is_hc {
                    ShadowLevel::None
                } else {
                    ShadowLevel::Sm
                };
                tt.arrow_size = 5.0;
                tt.border_width = 1.0;
                tt.border_color = Some(p.border);
                tt.arrow_width = None;
                tt.material = None;
            }),
            popover: PopoverTheme::build(|po| {
                po.background = Some(p.elevated);
                po.border_width = 1.0;
                po.border_color = Some(p.border);
                po.corner_radius = panel_r;
                po.shadow_level = if is_hc {
                    ShadowLevel::None
                } else {
                    ShadowLevel::Md
                };
                po.padding = 8.0;
            }),
            shortcut: ShortcutTheme::build(|sc| {
                sc.text = TextTier::Caption;
                sc.overlay_title = TextTier::Subtitle;
                sc.text_color = Some(p.text_tertiary);
                sc.overlay_width = 360.0;
                sc.overlay_padding = 20.0;
                sc.overlay_row_height = 28.0;
                sc.overlay_row_gap = 2.0;
            }),
            drag: DragTheme::build(|dg| {
                dg.preview_opacity = 0.78;
                dg.drop_highlight_color = Some(p.accent);
                dg.drop_highlight_border_width = 2.0;
                dg.drop_highlight_background_alpha = 0.14;
                dg.drop_highlight_glow = if is_hc { 0.0 } else { 6.0 };
                dg.invalid_indicator_color = Some(p.error);
                dg.source_drag_scale = 0.98;
                dg.source_drag_opacity = 0.65;
            }),
            dialog: DialogTheme::build(|dl| {
                dl.width = 420.0;
                dl.padding = 16.0;
                dl.title_text = TextTier::Subtitle;
                dl.body_text = TextTier::Body;
                dl.corner_radius = panel_r;
                dl.button_gap = 8.0;
                dl.section_gap = 14.0;
                dl.shadow = shadow_lg.softness;
                dl.background = Some(p.elevated);
                dl.title_color = Some(p.text_primary);
                dl.body_color = Some(p.text_secondary);
                dl.border_color = Some(p.border);
                dl.border_width = 1.0;
                dl.material = None;
            }),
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
            ShadowLevel::Xs => {
                ShadowPreset::new(1.5, Color::srgba(0.02, 0.05, 0.10, 0.08 * mult), [0.0, 0.5])
            }
            ShadowLevel::Sm => {
                ShadowPreset::new(3.0, Color::srgba(0.02, 0.05, 0.10, 0.10 * mult), [0.0, 1.0])
            }
            ShadowLevel::Md => {
                ShadowPreset::new(6.0, Color::srgba(0.02, 0.05, 0.10, 0.13 * mult), [0.0, 2.0])
            }
            ShadowLevel::Lg => ShadowPreset::new(
                12.0,
                Color::srgba(0.02, 0.05, 0.10, 0.16 * mult),
                [0.0, 4.0],
            ),
            ShadowLevel::Xl => ShadowPreset::new(
                18.0,
                Color::srgba(0.02, 0.05, 0.10, 0.20 * mult),
                [0.0, 6.0],
            ),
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
        Density::build(|d| {
            d.scale = 1.0;
            d.min_target_size = 24.0;
            d.text = TextDensity::Compact;
        })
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
        TypeScale::build(|ts| {
            ts.body_weight = 400;
            ts.heading_weight = 600;
            ts.label_weight = 500;
            ts.ramp = neutral
                .with_size(TextTier::Display, 24.0)
                .with_size(TextTier::Title, 18.0)
                .with_size(TextTier::Subtitle, 16.0)
                .with_size(TextTier::Heading, 14.0)
                .with_size(TextTier::Subheading, 13.0)
                .with_size(TextTier::Body, 12.0)
                .with_size(TextTier::Control, 12.0)
                .with_size(TextTier::Callout, 11.5)
                .with_size(TextTier::Caption, 11.0)
                .with_size(TextTier::Footnote, 10.0);
        })
    }

    fn motion_profile(&self) -> MotionProfile {
        MotionProfile::build(|m| {
            m.spring_duration = Duration::from_millis(180);
            m.spring_bounce = 0.0;
        })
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
    lumina_ui::set_preference_overrides(PreferenceOverrides::new().with_color_scheme(
        if dark_mode {
            ColorScheme::Dark
        } else {
            ColorScheme::Light
        },
    ));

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
