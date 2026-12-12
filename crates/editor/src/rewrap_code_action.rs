use super::*;

pub(crate) struct RewrapCodeActionProvider {
    editor: WeakEntity<Editor>,
}

impl RewrapCodeActionProvider {
    pub(crate) fn new(editor: WeakEntity<Editor>) -> Self {
        Self { editor }
    }
}

impl CodeActionProvider for RewrapCodeActionProvider {
    fn id(&self) -> Arc<str> {
        "rewrap_comment".into()
    }

    fn code_actions(
        &self,
        buffer: &Entity<Buffer>,
        range: Range<text::Anchor>,
        _window: &mut Window,
        cx: &mut App,
    ) -> Task<Result<Vec<CodeAction>>> {
        let snapshot = buffer.read(cx).snapshot();
        if !range_is_in_comments(&snapshot, range.clone()) {
            return Task::ready(Ok(Vec::new()));
        }

        let editor = self.editor.clone();
        cx.spawn(async move |cx| {
            let is_read_only = editor
                .read_with(cx, |editor, cx| editor.read_only(cx))
                .unwrap_or(true);
            if is_read_only {
                return Ok(Vec::new());
            }

            Ok(vec![CodeAction {
                server_id: LanguageServerId(usize::MAX),
                range,
                lsp_action: LspAction::Action(Box::new(lsp::CodeAction {
                    title: "Rewrap comment".to_string(),
                    ..Default::default()
                })),
                resolved: true,
            }])
        })
    }

    fn apply_code_action(
        &self,
        _buffer_handle: Entity<Buffer>,
        _action: CodeAction,
        _push_to_history: bool,
        _window: &mut Window,
        cx: &mut App,
    ) -> Task<Result<ProjectTransaction>> {
        let editor = self.editor.clone();
        cx.spawn(async move |cx| {
            editor.update(cx, |editor, cx| {
                editor.rewrap(RewrapOptions::default(), cx);
            })?;
            Ok(ProjectTransaction::default())
        })
    }
}

fn range_is_in_comments(snapshot: &BufferSnapshot, range: Range<text::Anchor>) -> bool {
    let start = range.start.to_point(snapshot);
    let end = range.end.to_point(snapshot);
    let end_row = if end.column == 0 && end.row > start.row {
        end.row - 1
    } else {
        end.row
    };

    let mut has_comment = false;
    for row in start.row..=end_row {
        if snapshot.is_line_blank(row) {
            continue;
        }
        if !row_is_comment(snapshot, row) {
            return false;
        }
        has_comment = true;
    }
    has_comment
}

fn row_is_comment(snapshot: &BufferSnapshot, row: u32) -> bool {
    let indent = snapshot.indent_size_for_line(row);
    let indent_end = Point::new(row, indent.len);
    let Some(language_scope) = snapshot.language_scope_at(indent_end) else {
        return false;
    };

    let line_len = snapshot.line_len(row);
    let line_ends_with = |suffix: &str| {
        if suffix.is_empty() {
            return false;
        }
        let Some(suffix_len) = u32::try_from(suffix.len()).ok() else {
            return false;
        };
        line_len.checked_sub(suffix_len).is_some_and(|col| {
            col >= indent.len && snapshot.contains_str_at(Point::new(row, col), suffix)
        })
    };

    if language_scope.override_name() == Some("comment") {
        for config in [
            language_scope.documentation_comment(),
            language_scope.block_comment(),
        ]
        .into_iter()
        .flatten()
        {
            if snapshot.contains_str_at(indent_end, &config.start)
                || line_ends_with(config.end.as_ref())
                || (!config.prefix.is_empty()
                    && snapshot.contains_str_at(indent_end, &config.prefix))
            {
                return true;
            }
        }
    }

    language_scope
        .line_comment_prefixes()
        .iter()
        .any(|prefix| snapshot.contains_str_at(indent_end, prefix))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor_tests::init_test;
    use crate::test::editor_test_context::EditorTestContext;
    use gpui::TestAppContext;
    use indoc::indoc;
    use language::{Language, LanguageConfig};
    use settings::LanguageSettingsContent;

    #[gpui::test]
    async fn test_rewrap_comment_code_action(cx: &mut TestAppContext) {
        init_test(cx, |settings| {
            settings.languages.0.extend([
                (
                    "Go".into(),
                    LanguageSettingsContent {
                        allow_rewrap: Some(language_settings::RewrapBehavior::InComments),
                        preferred_line_length: Some(40),
                        ..Default::default()
                    },
                ),
                (
                    "Plain Text".into(),
                    LanguageSettingsContent {
                        allow_rewrap: Some(language_settings::RewrapBehavior::Anywhere),
                        preferred_line_length: Some(40),
                        ..Default::default()
                    },
                ),
            ])
        });

        let mut cx = EditorTestContext::new(cx).await;
        let go_lang = languages::language("go", tree_sitter_go::LANGUAGE.into());
        cx.update_buffer(|buffer, cx| buffer.set_language(Some(go_lang), cx));

        // Long Go line comment: indicator appears, menu shows "Rewrap comment", applying rewraps.
        cx.set_state(indoc! {"
            // Lorem ipsum dolor sit amet, consectetur adipiscing elit.ˇ
        "});
        cx.executor().advance_clock(CODE_ACTIONS_DEBOUNCE_TIMEOUT);
        cx.run_until_parked();
        cx.update_editor(|editor, window, cx| {
            assert!(editor.has_available_code_actions_for_selection());
            editor.toggle_code_actions(
                &ToggleCodeActions {
                    deployed_from: None,
                    quick_launch: false,
                },
                window,
                cx,
            );
        });
        cx.run_until_parked();
        let apply_task = cx.update_editor(|editor, window, cx| {
            assert!(editor.context_menu_visible());
            let menu = editor.context_menu().borrow();
            let Some(CodeContextMenu::CodeActions(code_actions_menu)) = menu.as_ref() else {
                panic!("expected code actions menu");
            };
            let Some(CodeActionsItem::CodeAction { action, provider }) =
                code_actions_menu.actions.get(0)
            else {
                panic!("expected code action item");
            };
            assert_eq!(action.lsp_action.title(), "Rewrap comment");
            provider.apply_code_action(code_actions_menu.buffer.clone(), action, true, window, cx)
        });
        apply_task.await.unwrap();
        cx.assert_editor_state(indoc! {"
            // Lorem ipsum dolor sit amet,
            // consectetur adipiscing elit.ˇ
        "});

        // Already-wrapped short comment still shows indicator, and RunMenu excludes it.
        cx.set_state(indoc! {"
            // Short comment.ˇ
        "});
        cx.executor().advance_clock(CODE_ACTIONS_DEBOUNCE_TIMEOUT);
        cx.run_until_parked();
        cx.update_editor(|editor, window, cx| {
            assert!(editor.has_available_code_actions_for_selection());
            editor.toggle_code_actions(
                &ToggleCodeActions {
                    deployed_from: Some(CodeActionSource::RunMenu(DisplayRow(0))),
                    quick_launch: false,
                },
                window,
                cx,
            );
        });
        cx.run_until_parked();
        cx.update_editor(|editor, _, _| {
            assert!(!editor.context_menu_visible());
        });

        // Go block comment exposes Rewrap and rewraps when applied.
        cx.set_state(indoc! {"
            /*ˇ Lorem ipsum dolor sit amet, consectetur adipiscing elit. */
        "});
        cx.executor().advance_clock(CODE_ACTIONS_DEBOUNCE_TIMEOUT);
        cx.run_until_parked();
        cx.update_editor(|editor, window, cx| {
            assert!(editor.has_available_code_actions_for_selection());
            editor.toggle_code_actions(
                &ToggleCodeActions {
                    deployed_from: None,
                    quick_launch: false,
                },
                window,
                cx,
            );
        });
        cx.run_until_parked();
        let apply_task = cx.update_editor(|editor, window, cx| {
            let menu = editor.context_menu().borrow();
            let Some(CodeContextMenu::CodeActions(code_actions_menu)) = menu.as_ref() else {
                panic!("expected code actions menu");
            };
            let Some(CodeActionsItem::CodeAction { action, provider }) =
                code_actions_menu.actions.get(0)
            else {
                panic!("expected code action item");
            };
            provider.apply_code_action(code_actions_menu.buffer.clone(), action, true, window, cx)
        });
        apply_task.await.unwrap();
        cx.assert_editor_state(indoc! {"
            /*
             *ˇ Lorem ipsum dolor sit amet,
             * consectetur adipiscing elit.
             */
        "});

        // Code lines, blank lines, and trailing inline comments do not expose Rewrap.
        for state in [
            "package main\nfunc main() {ˇ}\n",
            "package main\nˇ\n",
            "package main\nvar x = 1 // trailing commentˇ\n",
        ] {
            cx.set_state(state);
            cx.executor().advance_clock(CODE_ACTIONS_DEBOUNCE_TIMEOUT);
            cx.run_until_parked();
            cx.update_editor(|editor, _, _| {
                assert!(
                    !editor.has_available_code_actions_for_selection(),
                    "unexpected code action for state: {state:?}"
                );
            });
        }

        // Multi-line selection ending at column 0 of the next code line is still inside comments.
        cx.set_state(indoc! {"
            «// First comment line
            // Second comment line
            ˇ»func main() {}
        "});
        cx.executor().advance_clock(CODE_ACTIONS_DEBOUNCE_TIMEOUT);
        cx.run_until_parked();
        cx.update_editor(|editor, _, _| {
            assert!(editor.has_available_code_actions_for_selection());
        });

        // Selection spanning both comments and code does not expose Rewrap.
        cx.set_state(indoc! {"
            «// Comment line
            func main() {}ˇ»
        "});
        cx.executor().advance_clock(CODE_ACTIONS_DEBOUNCE_TIMEOUT);
        cx.run_until_parked();
        cx.update_editor(|editor, _, _| {
            assert!(!editor.has_available_code_actions_for_selection());
        });

        // Plain text does not expose Rewrap even with allow_rewrap = Anywhere.
        let plaintext_lang = Arc::new(Language::new(
            LanguageConfig {
                name: "Plain Text".into(),
                ..LanguageConfig::default()
            },
            None,
        ));
        cx.update_buffer(|buffer, cx| buffer.set_language(Some(plaintext_lang), cx));
        cx.set_state(indoc! {"
            Lorem ipsum dolor sit amet, consectetur adipiscing elit.ˇ
        "});
        cx.executor().advance_clock(CODE_ACTIONS_DEBOUNCE_TIMEOUT);
        cx.run_until_parked();
        cx.update_editor(|editor, _, _| {
            assert!(!editor.has_available_code_actions_for_selection());
        });
    }
}
