from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "Application" / "Site" / "Frontend" / "index.html"
STYLES = ROOT / "Application" / "Site" / "Frontend" / "styles.css"


class UIContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.html = TEMPLATE.read_text(encoding="utf-8")
        cls.css = STYLES.read_text(encoding="utf-8")

    def test_schedule_period_picker_only_appears_in_creation_dialog(self) -> None:
        self.assertIn('id="schedule-dialog"', self.html)
        self.assertIn('name="period"', self.html)
        self.assertIn("фиксированный формат", self.html)
        self.assertNotIn("data-period-switch", self.html)
        self.assertNotIn("view-switch", self.html)

    def test_schedule_context_menu_supports_pin_and_delete(self) -> None:
        self.assertIn('id="context-pin"', self.html)
        self.assertIn('id="context-delete"', self.html)
        self.assertIn('addEventListener("contextmenu"', self.html)
        self.assertIn("/api/schedules/${contextScheduleId}/pin", self.html)
        self.assertIn("/api/schedules/${contextScheduleId}", self.html)

    def test_chat_is_a_separate_right_dock_and_recent_chats_section_is_absent(self) -> None:
        self.assertIn('class="chat-dock"', self.html)
        self.assertIn("grid-template-columns: minmax(0, 1fr) 360px", self.css)
        self.assertNotIn("Недавние чаты", self.html)
        self.assertNotIn("assistant-mark", self.html)
        self.assertNotIn('class="chat-tabs"', self.html)

    def test_only_event_and_deadline_creation_controls_are_visible(self) -> None:
        self.assertIn('id="event-dialog"', self.html)
        self.assertIn('id="deadline-dialog"', self.html)
        self.assertIn('name="color"', self.html)
        self.assertIn("deadline-cross", self.html)
        self.assertIn("height: 2px", self.css)
        self.assertIn("height: 10px", self.css)
        self.assertIn("event-line-preview", self.html)

    def test_chat_hides_internal_agent_trace_and_uses_chat_titles(self) -> None:
        self.assertIn("selected_chat.title if selected_chat else 'Секретарь'", self.html)
        self.assertIn('id="chat-dropdown-trigger"', self.html)
        self.assertIn("chat-dropdown-option", self.css)
        self.assertNotIn('class="agent-trace"', self.html)
        self.assertIn("--chat-accent", self.css)
        self.assertIn("::-webkit-scrollbar", self.css)
        self.assertIn("/api/chats/<int:chat_id>/messages", (ROOT / "Application" / "Site" / "app.py").read_text(encoding="utf-8"))

    def test_transient_llm_failure_has_a_safe_retry_control(self) -> None:
        app_source = (ROOT / "Application" / "Site" / "app.py").read_text(encoding="utf-8")
        self.assertIn('retry: true', self.html)
        self.assertIn('↻ Отправить запрос повторно', self.html)
        self.assertIn('if (result.retryable) attachRetryButton(errorRow, command)', self.html)
        self.assertIn('is_retryable_turn(messages, clean_command)', app_source)
        self.assertIn('"retryable": bool(result.get("retryable"))', app_source)

    def test_schedule_creation_button_is_above_the_schedule_list(self) -> None:
        button_pos = self.html.index('class="new-schedule-button"')
        list_pos = self.html.index('class="schedule-list"')
        self.assertLess(button_pos, list_pos)

    def test_scrollbars_are_hidden_without_disabling_scrolling(self) -> None:
        self.assertIn("*::-webkit-scrollbar", self.css)
        self.assertIn("scrollbar-width: none", self.css)
        self.assertIn("overflow-y: auto", self.css)

    def test_chat_switcher_remains_visible_with_a_single_visible_chat(self) -> None:
        self.assertIn('<nav class="chat-switcher" aria-label="Выбор диалога">', self.html)
        self.assertNotIn('{% if chats|length > 1 %}', self.html)
        self.assertIn('id="chat-dropdown-trigger"', self.html)

    def test_chats_have_an_individual_accent_and_dropdown_switcher(self) -> None:
        self.assertIn('id="chat-dropdown-trigger"', self.html)
        self.assertIn("--chat-option-accent", self.html)
        self.assertIn("selected_chat_accent", (ROOT / "Application" / "Site" / "app.py").read_text(encoding="utf-8"))
        self.assertIn("chat-dropdown-menu", self.html)
        self.assertIn('chatDropdownMenu.style.position = "fixed"', self.html)
        self.assertIn("visualViewport?.addEventListener(\"resize\"", self.html)
        self.assertIn("grid-template-columns: repeat(2, minmax(0, 1fr))", self.css)
        self.assertNotIn('id="chat-select"', self.html)
        self.assertIn("chat-dropdown-option-title", self.css)
        self.assertIn("dropdownCurrent.textContent = result.chat_title", self.html)

    def test_model_picker_has_five_cost_ranked_models_and_per_request_restore(self) -> None:
        self.assertIn('id="model-picker-trigger"', self.html)
        self.assertIn('id="model-picker-menu"', self.html)
        self.assertIn('data-model-id="{{ model.id }}"', self.html)
        self.assertIn('model-quality-scale', self.html)
        self.assertIn('data-model-quality', self.html)
        self.assertNotIn('model_options|reverse', self.html)
        self.assertIn('version-restore-button', self.html)
        self.assertIn('data-restore-url', self.html)
        app_source = (ROOT / "Application" / "Site" / "app.py").read_text(encoding="utf-8")
        self.assertIn('/api/schedules/<int:schedule_id>/versions/<int:version_id>/restore', app_source)
        self.assertIn('schedule_versions.record_change', app_source)
        self.assertIn('schedule_version_context', app_source)
        self.assertIn('window.refreshTimelineFromServer = refreshTimelineFromServer', self.html)
        self.assertIn('/timeline', app_source)

    def test_eight_named_color_choices_and_inline_editor_palette(self) -> None:
        app_source = (ROOT / "Application" / "Site" / "app.py").read_text(encoding="utf-8")
        self.assertIn("COLOR_PALETTE = database.BASE_COLOR_PALETTE", app_source)
        database_source = (ROOT / "Application" / "Database" / "database.py").read_text(encoding="utf-8")
        palette_block = database_source.split("BASE_COLOR_PALETTE = [", 1)[1].split("\n]", 1)[0]
        self.assertEqual(palette_block.count('{"name": "'), 8)
        self.assertIn('class="event-color-picker"', self.html)
        self.assertIn('data-event-color-picker', self.html)
        self.assertIn('class="event-color-chip', self.html)
        self.assertIn('colorMenu.className = "timeline-color-options"', self.html)
        self.assertIn('form.append(colorField, titleField.wrapper', self.html)
        self.assertIn('colorPreview.className = "color-preview"', self.html)
        self.assertIn('option.className = "timeline-color-option"', self.html)
        self.assertIn('colorName.className = "color-selected-name"', self.html)
        self.assertIn('aria-expanded="false"', self.html)
        self.assertNotIn('class="color-palette"', self.html)
        self.assertIn('fetch(composerForm.dataset.apiUrl', self.html)
        self.assertIn('Размышляю', self.html)
        self.assertNotIn('type = "color"', self.html)

    def test_timeline_color_filters_reflect_data_presence_and_hide_records(self) -> None:
        self.assertIn('style="--filter-color: {{ color.value }}"', self.html)
        self.assertIn('colorFilterStorageKey', self.html)
        self.assertIn('localStorage.getItem(colorFilterStorageKey)', self.html)
        self.assertIn('localStorage.setItem(colorFilterStorageKey', self.html)
        self.assertIn('colorCounts.get(color)', self.html)
        self.assertIn('normalizeFilterColor(button.dataset.colorFilter)', self.html)
        self.assertIn('normalizeFilterColor(item.dataset.color)', self.html)
        self.assertIn('button.classList.toggle("has-records", hasRecords)', self.html)
        self.assertIn('button.classList.toggle("no-records", !hasRecords)', self.html)
        self.assertIn('item.hidden = hiddenTimelineColors.has(color)', self.html)
        self.assertIn('.timeline-color-filter.has-records i', self.css)
        self.assertIn('.timeline-color-filter.no-records i', self.css)
        self.assertIn('.timeline-color-filter.is-hidden', self.css)
        self.assertIn('timeline-color-filter.no-records', self.css)



if __name__ == "__main__":
    unittest.main()
